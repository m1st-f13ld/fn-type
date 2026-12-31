// Native full-context GigaAM v4 RNN-T. Adapted from aystream/gigaam-mlx
// (3cc96995), zapformer.py and model.py. See assets/licenses/gigaam-mlx.txt.
// Only mel features and token IDs pass over anonymous pipes. No audio files.
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mlx::core;
using std::string;

array silu(const array& x) { return x * sigmoid(x); }

struct Position {
    array c, s;
    explicit Position(const array& phase)
        : c(astype(cos(phase), float16)), s(astype(sin(phase), float16)) {}

    // Rotate adjacent pairs in each head. Tables are rounded to FP16.
    array apply(const array& x) const {
        auto pair = reshape(x, {1, x.shape(1), x.shape(2), 16, 2});
        auto a = take(pair, 0, -1), b = take(pair, 1, -1);
        return reshape(stack({a*c - b*s, a*s + b*c}, -1), x.shape());
    }
};

// An RNN-T prediction depends on previous tokens only. It stays valid for
// the same prefix even when more audio changes the acoustic encoder output.
// Frame positions only guide the fast path. Never accept an unchecked token.
struct Step {
    int frame;
    uint32_t id;
    array hidden, cell, prediction;
};
using Draft = std::vector<Step>;
constexpr size_t max_draft_tokens = 512;

class Model {
    std::unordered_map<string, array> weights;
    const array& w(const string& key) const { return weights.at(key); }

    array linear(const string& name, const array& x) const {
        return addmm(w(name+".bias"), x, transpose(w(name+".weight")));
    }

    array frontend(array x) const {
        const string p = "encoder.encoder_embed.";
        auto causal = [](const array& a) {
            return pad(a, {{0,0}, {2,0}, {1,1}, {0,0}});
        };
        auto conv = [&](const string& name, array a, int stride=1, int groups=1) {
            return conv2d(a, w(p+name+".weight"), {stride,stride}, {stride-1,0},
                          {1,1}, groups) + w(p+name+".bias");
        };
        x = silu(conv("conv1", causal(x)));
        x = silu(conv("conv2", x, 2));
        x = silu(conv("conv3", x, 2));
        auto next = conv("convnext.depthwise_conv", causal(x), 1, 64);
        next = silu(conv("convnext.pointwise_conv1", next));
        x = x + conv("convnext.pointwise_conv2", next);
        return linear(p+"out", reshape(transpose(x, {0,1,3,2}), {1,-1,960}));
    }

    array attention(const string& p, const array& input, const array& x,
                    const Position& pos, const std::optional<array>& mask) const {
        auto heads = [&](array a) {
            return transpose(reshape(a, {1, x.shape(1), -1, 32}), {0,2,1,3});
        };
        auto norm = fast::rms_norm(input, w(p+"in_norm.weight"), 1e-6f);
        auto qk = split(linear(p+"qk_in_proj", norm), 2, -1);
        auto vg = split(linear(p+"vg_in_proj", x), 3, -1);
        auto y = fast::scaled_dot_product_attention(
            pos.apply(heads(qk[0])), pos.apply(heads(qk[1])),
            heads(vg[0]*sigmoid(vg[1])), 1.f/std::sqrt(32.f), -1, "", mask);
        y = reshape(transpose(y, {0,2,1,3}), vg[2].shape());
        return linear(p+"out_proj", y*sigmoid(vg[2]));
    }

    array convolution(const string& p, const array& x, int valid) const {
        auto pair = split(linear(p+"in_proj", x), 2, -1);
        auto a = pair[0];
        if (valid < x.shape(1))
            a = a * reshape(astype(less(arange(x.shape(1)), array(valid)), float16), {1,-1,1});
        auto avg = astype(sum(astype(a, float32), 1, true) / float(valid), float16)
                 * w(p+"weighted_mean_weights");
        auto y = conv1d(a, w(p+"depthwise_conv.weight"), 1, 2, 1, x.shape(2))
               + w(p+"depthwise_conv.bias");
        return linear(p+"out_proj", silu((y + avg)*sigmoid(pair[1])));
    }

    array stage(int index, array input, int valid) const {
        const string p = "encoder.encoders."+std::to_string(index)+".";
        const int n = input.shape(1);
        auto freq = 1.f / power(array(10000.f), arange(0.,32.,2.,float32)/32.f);
        Position pos(outer(arange(n, float32), freq));
        std::optional<array> mask;
        if (valid < n)
            mask = reshape(less(arange(n), array(valid)), {1,1,1,n});
        auto proj = w(p+"proj.weight") * (1.f/std::sqrt(float(input.shape(2)))/0.3f);
        auto x = matmul(input, transpose(proj));
        auto scales = w(p+"residual_scales");
        auto bypass = take(scales, 0, 0)*x;
        x = x*w(p+"input_scale");
        for (int i = 0; i < (index == 1 ? 11 : 4); ++i) {
            const string layer = p+"layers."+std::to_string(i)+".";
            auto residual = x;
            auto feed = [&](const string& ff) {
                return linear(layer+ff+".out_proj", silu(linear(layer+ff+".in_proj", x)));
            };
            x = x + feed("feed_forward1");
            x = x + attention(layer+"self_attn.", residual, x, pos, mask);
            if (index != 1) {
                x = x + convolution(layer+"conv_module.", x, valid);
                x = x + feed("feed_forward2");
            }
            x = fast::rms_norm(residual + 0.25f*(x-residual), w(layer+"norm.weight"), 1e-6f);
            bypass = bypass + take(scales, i+1, 0)*x;
        }
        return input + matmul(bypass, proj);
    }

    array encode(array mel) const {
        auto x = frontend(astype(mel, float16));
        const int n = x.shape(1);
        // Middle stage consumes pairs of frames. Exclude padding from both
        // attention and convolution, including the first frame after a gap.
        if (n % 2) x = pad(x, {{0,0},{0,1},{0,0}});
        x = stage(0, x, n);
        if (n % 2)
            x = x * reshape(astype(less(arange(n+1), array(n)), float16), {1,-1,1});
        x = stage(1, reshape(x, {1,-1,1536}), (n+1)/2);
        x = stage(2, reshape(x, {1,-1,768}), n);
        x = astype(reshape(slice(x, {0,0,0}, {1,n,768}), {n,768}), float32);
        auto eps = astype(w("encoder.out_norm.eps"), float32);
        auto scale = astype(w("encoder.out_norm.scale"), float32);
        auto out = x * (scale*rsqrt(mean(x*x, -1, true) + eps*eps));
        return linear("joint.enc_proj", astype(out, float16));
    }

public:
    explicit Model(const string& filename) : weights(load_safetensors(filename).first) {
        std::vector<array> all;
        for (auto& [key, value] : weights) {
            value = astype(value, float16);
            all.push_back(value);
        }
        eval(all);
    }

    std::vector<uint32_t> decode(const std::vector<float>& data, int frames,
                                 Draft& draft, bool remember) const {
        auto enc = encode(array(data.begin(), {1,frames,64,1}));
        eval(enc);
        std::vector<uint32_t> ids;
        auto h = zeros({1,320}, float16), c = h;
        int t = 0, symbols = 0;
        Draft next;
        // Batch the joint network around the previous emission positions.
        // A different prediction or a gap outside the window ends replay.
        // Resume normal greedy decoding at the last verified prefix.
        if (!draft.empty()) {
            // A pause can be much longer than a normal gap between tokens.
            // Pack variable-length spans to cover pauses and avoid padding
            // every prediction to the longest gap in a sentence.
            std::vector<int> positions, owners, offsets{0};
            std::vector<array> predictions;
            int previous = 0;
            for (const auto& step : draft) {
                const int from = std::max(0, previous-3);
                if (from >= enc.shape(0)) break;
                const int end = std::min(step.frame+4, enc.shape(0));
                for (int i=from; i<end; ++i) {
                    positions.push_back(i);
                    owners.push_back(int(predictions.size()));
                }
                offsets.push_back(int(positions.size()));
                predictions.push_back(step.prediction);
                previous = step.frame;
            }
            const int rows = int(positions.size());
            auto gathered = take(enc, array(positions.begin(), {rows}), 0);
            auto predicted = take(concatenate(predictions, 0), array(owners.begin(), {rows}), 0);
            auto y = gathered + predicted;
            auto top = argmax(linear("joint.out", maximum(y, array(0.f, float16))), -1);
            eval(top);
            const auto* labels = top.data<uint32_t>();
            for (size_t k=0; k<predictions.size(); ++k) {
                const auto& step = draft[k];
                int from = positions[offsets[k]];
                int end = from + offsets[k+1] - offsets[k];
                if (t < from || t >= end) break;
                int frame = t;
                while (frame < end && labels[offsets[k]+frame-from] == 1024) ++frame;
                if (frame == end || labels[offsets[k]+frame-from] != step.id) break;
                if (frame != t) symbols = 0;
                t = frame;
                h = step.hidden;
                c = step.cell;
                ids.push_back(step.id);
                if (remember) next.push_back({t,step.id,h,c,step.prediction});
                if (++symbols == 10) { ++t; symbols = 0; }
            }
        }
        while (t < enc.shape(0)) {
            auto input = ids.empty() ? zeros({1,320}, float16)
                         : reshape(take(w("decoder.embed.weight"), int(ids.back()), 0), {1,320});
            auto gates = addmm(w("decoder.lstm.bias"), input, transpose(w("decoder.lstm.Wx")));
            if (!ids.empty()) gates = addmm(gates, h, transpose(w("decoder.lstm.Wh")));
            auto g = split(gates, 4, -1);
            c = sigmoid(g[1])*c + sigmoid(g[0])*tanh(g[2]);
            h = sigmoid(g[3])*tanh(c);
            auto prediction = linear("joint.pred_proj", h);
            eval(prediction, h, c);
            // All blank frames use the same predictor state. Stop at the
            // first emitted symbol, recompute only then.
            while (t < enc.shape(0)) {
                int end = std::min(t+32, enc.shape(0));
                auto y = slice(enc, {t,0}, {end,320}) + prediction;
                auto top = argmax(linear("joint.out", maximum(y, array(0.f, float16))), -1);
                eval(top);
                const auto* labels = top.data<uint32_t>();
                int i = 0;
                while (i < end-t && labels[i] == 1024) ++i;
                if (i) symbols = 0;
                t += i;
                if (t == end) continue;
                ids.push_back(labels[i]);
                if (remember && next.size() < max_draft_tokens)
                    next.push_back({t,labels[i],h,c,prediction});
                if (++symbols == 10) { ++t; symbols = 0; }
                break;
            }
        }
        draft = std::move(next);
        return ids;
    }
};

void send(uint32_t count, const uint32_t* ids = nullptr) {
    std::cout.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (ids) std::cout.write(reinterpret_cast<const char*>(ids), count*sizeof(*ids));
    std::cout.flush();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    mlx::core::metal::set_metallib_path(argv[2]);
    if (!mlx::core::metal::is_available()) throw std::runtime_error("Metal unavailable");
    mlx::core::set_default_device(mlx::core::Device::gpu);
    mlx::core::set_cache_limit(64u<<20);
    Model model(argv[1]);
    send(0); // Ready
    Draft draft;
    uint32_t header;
    while (std::cin.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        // Mode 0: isolated file, 1: revise draft, 2: finalize, 3: forget.
        const uint32_t mode = header >> 16, frames = header & 0xffff;
        if (mode == 3 && !frames) {
            draft.clear();
            send(0);
            continue;
        }
        if (mode > 2 || frames == 0 || frames > 2400) return 3;
        if (mode == 0) draft.clear();
        std::vector<float> input(frames*64);
        if (!std::cin.read(reinterpret_cast<char*>(input.data()), input.size()*sizeof(float))) return 4;
        auto ids = model.decode(input, int(frames), draft, mode == 1);
        send(uint32_t(ids.size()), ids.data());
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FnType MLX: " << error.what() << '\n';
    return 1;
}
