// nearfield: approximate nearest-neighbour search with an HNSW graph.
// Header-only C++17. SIMD kernels for AVX-512, AVX2, NEON and WebAssembly.
//
// Thread safety: any number of threads may call search() at once. add(), remove(),
// reorder() and load() need exclusive access; add() runs its own worker threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef NF_SINGLE_THREADED
#include <exception>
#include <mutex>
#include <thread>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#define NF_X86 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define NF_NEON 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define NF_WASM 1
#endif

#if defined(__cpp_exceptions)
#include <stdexcept>
#define NF_THROW(msg) throw std::runtime_error(msg)
#else
#define NF_THROW(msg) std::abort()
#endif

namespace nearfield {

// ---------------------------------------------------------------- distance kernels
// Squared Euclidean distance on float vectors and on 8-bit codes.
namespace kernels {

using F32Fn = float (*)(const float*, const float*, size_t);
using U8Fn = uint32_t (*)(const uint8_t*, const uint8_t*, size_t);

inline float l2_f32_scalar(const float* a, const float* b, size_t n) {
  float s = 0;
  for (size_t i = 0; i < n; ++i) { float d = a[i] - b[i]; s += d * d; }
  return s;
}
inline uint32_t l2_u8_scalar(const uint8_t* a, const uint8_t* b, size_t n) {
  uint32_t s = 0;
  for (size_t i = 0; i < n; ++i) { int d = int(a[i]) - int(b[i]); s += uint32_t(d * d); }
  return s;
}

#if NF_X86
__attribute__((target("avx2,fma"))) inline float l2_f32_avx2(const float* a, const float* b, size_t n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, _mm256_add_ps(s0, s1));
  float s = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
  return s + l2_f32_scalar(a + i, b + i, n - i);
}
__attribute__((target("avx2"))) inline uint32_t l2_u8_avx2(const uint8_t* a, const uint8_t* b, size_t n) {
  __m256i s = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    __m256i y = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    __m256i d = _mm256_sub_epi16(x, y);
    s = _mm256_add_epi32(s, _mm256_madd_epi16(d, d));
  }
  alignas(32) uint32_t t[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(t), s);
  return std::accumulate(t, t + 8, 0u) + l2_u8_scalar(a + i, b + i, n - i);
}
__attribute__((target("avx512f"))) inline float l2_f32_avx512(const float* a, const float* b, size_t n) {
  __m512 s0 = _mm512_setzero_ps(), s1 = s0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
    s0 = _mm512_fmadd_ps(d0, d0, s0);
    s1 = _mm512_fmadd_ps(d1, d1, s1);
  }
  while (i < n) {  // masked loads handle the tail without a scalar loop
    size_t left = std::min<size_t>(16, n - i);
    __mmask16 m = __mmask16((1u << left) - 1);
    __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
    s0 = _mm512_fmadd_ps(d, d, s0);
    i += left;
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}
__attribute__((target("avx512f,avx512bw"))) inline uint32_t l2_u8_avx512(const uint8_t* a, const uint8_t* b, size_t n) {
  __m512i s = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    __m512i x = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
    __m512i y = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    __m512i d = _mm512_sub_epi16(x, y);
    s = _mm512_add_epi32(s, _mm512_madd_epi16(d, d));
  }
  return uint32_t(_mm512_reduce_add_epi32(s)) + l2_u8_scalar(a + i, b + i, n - i);
}
#endif

#if NF_NEON
inline float l2_f32_neon(const float* a, const float* b, size_t n) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s0 = vfmaq_f32(s0, d0, d0);
    s1 = vfmaq_f32(s1, d1, d1);
  }
  return vaddvq_f32(vaddq_f32(s0, s1)) + l2_f32_scalar(a + i, b + i, n - i);
}
inline uint32_t l2_u8_neon(const uint8_t* a, const uint8_t* b, size_t n) {
  uint32x4_t s = vdupq_n_u32(0);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    uint8x16_t d = vabdq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
    s = vpadalq_u16(s, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
    s = vpadalq_u16(s, vmull_high_u8(d, d));
  }
  return vaddvq_u32(s) + l2_u8_scalar(a + i, b + i, n - i);
}
#endif

#if NF_WASM
inline float l2_f32_wasm(const float* a, const float* b, size_t n) {
  v128_t s = wasm_f32x4_splat(0);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    v128_t d = wasm_f32x4_sub(wasm_v128_load(a + i), wasm_v128_load(b + i));
    s = wasm_f32x4_add(s, wasm_f32x4_mul(d, d));
  }
  return wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) +
         wasm_f32x4_extract_lane(s, 3) + l2_f32_scalar(a + i, b + i, n - i);
}
inline uint32_t l2_u8_wasm(const uint8_t* a, const uint8_t* b, size_t n) {
  v128_t s = wasm_i32x4_splat(0);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    v128_t d = wasm_i16x8_sub(wasm_u16x8_load8x8(a + i), wasm_u16x8_load8x8(b + i));
    s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(d, d));
  }
  return uint32_t(wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) + wasm_i32x4_extract_lane(s, 2) +
                  wasm_i32x4_extract_lane(s, 3)) + l2_u8_scalar(a + i, b + i, n - i);
}
#endif

struct Set { F32Fn f32; U8Fn u8; const char* name; };

// Picks the best kernel the CPU supports at run time, so one binary runs everywhere.
inline Set best() {
#if NF_X86
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return {l2_f32_avx512, l2_u8_avx512, "avx512"};
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return {l2_f32_avx2, l2_u8_avx2, "avx2"};
#elif NF_NEON
  return {l2_f32_neon, l2_u8_neon, "neon"};
#elif NF_WASM
  return {l2_f32_wasm, l2_u8_wasm, "wasm-simd128"};
#endif
  return {l2_f32_scalar, l2_u8_scalar, "scalar"};
}
}  // namespace kernels

// ---------------------------------------------------------------- types
enum class Metric : uint32_t { L2 = 0, Cosine = 1 };
enum class Storage : uint32_t { F32 = 0, U8 = 1 };  // U8 keeps one byte per dimension

struct Hit { uint32_t label; float distance; };

struct Params {
  uint32_t dim = 0;
  uint32_t M = 16;                 // links per node above level 0; level 0 keeps 2M
  uint32_t ef_construction = 200;  // beam width while building
  Metric metric = Metric::L2;
  Storage storage = Storage::F32;
  uint32_t seed = 42;
};

// ---------------------------------------------------------------- index
class Index {
 public:
  explicit Index(Params p) : p_(p), k_(kernels::best()) {
    if (p.dim == 0 || p.dim > 65536) NF_THROW("dim must be between 1 and 65536");
    if (p.M < 2 || p.M > 512) NF_THROW("M must be between 2 and 512");
    if (p.ef_construction < 1) NF_THROW("ef_construction must be positive");
    layout();
  }

  size_t size() const { return n_; }
  size_t live() const { return n_ - removed_; }
  const Params& params() const { return p_; }
  const char* kernel() const { return k_.name; }
  int max_level() const { return max_level_; }

  size_t memory_bytes() const {
    size_t b = cap_ * stride_ + labels_.capacity() * 4 + dead_.capacity() + upper_.capacity() * sizeof(upper_[0]);
    for (auto& u : upper_) b += u.capacity() * 4;
    return b;
  }

  // Adds n row-major vectors. labels may be null, giving size(), size()+1, ...
  void add(const float* x, size_t n, const uint32_t* labels = nullptr, unsigned threads = 0) {
    if (n == 0) return;
    if (n_ + n >= kNone) NF_THROW("too many vectors");
    for (size_t i = 0; i < n * p_.dim; ++i)
      if (!std::isfinite(x[i])) NF_THROW("vectors must not contain NaN or infinity");
    std::vector<uint32_t> fresh(n);
    for (size_t i = 0; i < n; ++i) fresh[i] = labels ? labels[i] : uint32_t(n_ + i);
    {  // validate every label before changing anything, so a failed add leaves the index intact
      std::vector<uint32_t> s(fresh);
      std::sort(s.begin(), s.end());
      if (std::adjacent_find(s.begin(), s.end()) != s.end()) NF_THROW("duplicate label in batch");
      for (uint32_t l : fresh) if (by_label_.count(l)) NF_THROW("label already exists");
    }
    if (p_.storage == Storage::U8 && n_ == 0) fit_range(x, n);
    const size_t first = n_;
    reserve(n_ + n);
    std::vector<float> tmp(p_.dim);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t id = uint32_t(first + i);
      encode(prepare(x + i * p_.dim, tmp), vec(id));
      *links0(id) = 0;
      labels_.push_back(fresh[i]);
      dead_.push_back(0);
      by_label_[fresh[i]] = id;
      const int lv = random_level(id);
      upper_.emplace_back(size_t(lv) * (p_.M + 1), 0u);
    }
    n_ += n;
    size_t start = first;
    if (entry_ == kNone) { entry_ = uint32_t(first); max_level_ = level(entry_); ++start; }
    link_all(start, n_, threads);
  }

  // The stored vector for a label (unit length for cosine, rounded to 8 bits for U8 storage).
  std::vector<float> get(uint32_t label) const {
    auto it = by_label_.find(label);
    if (it == by_label_.end()) NF_THROW("label not found");
    std::vector<float> out(p_.dim);
    const uint8_t* v = vec(it->second);
    if (p_.storage == Storage::F32) std::memcpy(out.data(), v, vec_bytes_);
    else for (uint32_t i = 0; i < p_.dim; ++i) out[i] = lo_ + float(v[i]) * step_;
    return out;
  }

  // Marks a vector as removed. It still routes searches but is never returned.
  bool remove(uint32_t label) {
    auto it = by_label_.find(label);
    if (it == by_label_.end()) return false;
    dead_[it->second] = 1;
    ++removed_;
    by_label_.erase(it);
    return true;
  }

  // k approximate nearest neighbours, closest first. A larger ef is slower and more accurate.
  // evaluated, if given, receives the number of distance computations.
  std::vector<Hit> search(const float* q, size_t k, size_t ef = 64, size_t* evaluated = nullptr) const {
    std::vector<Hit> out;
    if (evaluated) *evaluated = 0;
    if (entry_ == kNone || k == 0) return out;
    Query query(*this, q);
    ef = std::max(ef, k);
    size_t evals = 1;
    uint32_t cur = entry_;
    float d = query.dist(cur);
    for (int l = max_level_; l > 0; --l) greedy(query, cur, d, l, evals, false);
    auto ctx = context();
    beam(query, cur, d, ef, 0, *ctx, evals, false, /*skip_dead=*/true);
    release(std::move(ctx), out, k);
    if (evaluated) *evaluated = evals;
    return out;
  }

  // Exact k nearest neighbours by scanning everything: the reference for recall.
  std::vector<Hit> exact(const float* q, size_t k) const {
    Query query(*this, q);
    std::priority_queue<Cand> top;
    for (uint32_t i = 0; i < n_; ++i) {
      if (dead_[i]) continue;
      const float d = query.dist(i);
      if (top.size() < k) top.push({d, i});
      else if (k && d < top.top().first) { top.pop(); top.push({d, i}); }
    }
    std::vector<Hit> out(top.size());
    for (size_t i = out.size(); i-- > 0; top.pop()) out[i] = {labels_[top.top().second], real(top.top().first)};
    return out;
  }

  // Renumbers nodes in breadth-first graph order, so neighbours in the graph are close in memory
  // and in id order. The benchmarks show no clear speedup from this; the demo uses the ordering
  // to pack similar photos into the same image file. Results do not change.
  void reorder() {
    if (n_ == 0) return;
    std::vector<uint32_t> order, to(n_, kNone);
    order.reserve(n_);
    auto visit = [&](uint32_t s) {
      if (to[s] != kNone) return;
      size_t head = order.size();
      to[s] = uint32_t(order.size());
      order.push_back(s);
      for (; head < order.size(); ++head) {
        const uint32_t* L = links0(order[head]);
        for (uint32_t j = 1; j <= L[0]; ++j)
          if (to[L[j]] == kNone) { to[L[j]] = uint32_t(order.size()); order.push_back(L[j]); }
      }
    };
    visit(entry_);
    for (uint32_t i = 0; i < n_; ++i) visit(i);

    Buffer fresh = allocate(n_ * stride_);
    std::vector<uint32_t> labels(n_);
    std::vector<uint8_t> dead(n_);
    std::vector<std::vector<uint32_t>> upper(n_);
    for (uint32_t i = 0; i < n_; ++i) {
      const uint32_t old = order[i];
      std::memcpy(fresh.get() + i * stride_, data_.get() + old * stride_, stride_);
      uint32_t* L = reinterpret_cast<uint32_t*>(fresh.get() + i * stride_);
      for (uint32_t j = 1; j <= L[0]; ++j) L[j] = to[L[j]];
      labels[i] = labels_[old];
      dead[i] = dead_[old];
      upper[i] = std::move(upper_[old]);
      for (size_t b = 0; b < upper[i].size(); b += p_.M + 1)
        for (uint32_t j = 1; j <= upper[i][b]; ++j) upper[i][b + j] = to[upper[i][b + j]];
    }
    data_ = std::move(fresh);
    cap_ = n_;
    labels_ = std::move(labels);
    dead_ = std::move(dead);
    upper_ = std::move(upper);
    entry_ = to[entry_];
    for (auto& kv : by_label_) kv.second = to[kv.second];
  }

  const std::vector<uint32_t>& labels() const { return labels_; }

  // ---- persistence: little-endian, checksummed, fully validated on load
  std::vector<uint8_t> serialize() const {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { auto c = static_cast<const uint8_t*>(p); b.insert(b.end(), c, c + n); };
    const uint32_t head[] = {kMagic, kVersion, p_.dim, p_.M, p_.ef_construction, uint32_t(p_.metric),
                             uint32_t(p_.storage), p_.seed, uint32_t(n_), entry_, uint32_t(max_level_)};
    put(head, sizeof head);
    put(&lo_, 4);
    put(&step_, 4);
    put(labels_.data(), n_ * 4);
    put(dead_.data(), n_);
    for (uint32_t i = 0; i < n_; ++i) {
      const uint32_t* L = links0(i);
      put(L, 4 * (1 + size_t(L[0])));
      put(vec(i), vec_bytes_);
      const uint32_t lv = uint32_t(level(i));
      put(&lv, 4);
      put(upper_[i].data(), upper_[i].size() * 4);
    }
    const uint64_t sum = checksum(b.data(), b.size());
    put(&sum, 8);
    return b;
  }

  static Index deserialize(const uint8_t* buf, size_t size) {
    if (size < 60) NF_THROW("index file is truncated");
    uint64_t sum;
    std::memcpy(&sum, buf + size - 8, 8);
    if (sum != checksum(buf, size - 8)) NF_THROW("index file is corrupt (checksum mismatch)");
    size_t at = 0;
    const size_t end = size - 8;
    auto get = [&](void* p, size_t n) {
      if (n > end - at) NF_THROW("index file is truncated");
      if (n) std::memcpy(p, buf + at, n);
      at += n;
    };
    uint32_t h[11];
    get(h, sizeof h);
    if (h[0] != kMagic) NF_THROW("not a nearfield index");
    if (h[1] != kVersion) NF_THROW("unsupported index version");
    if (h[5] > 1 || h[6] > 1) NF_THROW("index file has invalid parameters");
    Params p;
    p.dim = h[2]; p.M = h[3]; p.ef_construction = h[4];
    p.metric = Metric(h[5]); p.storage = Storage(h[6]); p.seed = h[7];
    Index x(p);
    const size_t n = h[8];
    if (n > end) NF_THROW("index file has invalid size");
    get(&x.lo_, 4);
    get(&x.step_, 4);
    x.reserve(n);
    x.labels_.resize(n);
    x.dead_.resize(n);
    get(x.labels_.data(), n * 4);
    get(x.dead_.data(), n);
    x.upper_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t* L = x.links0(i);
      get(L, 4);
      if (L[0] > 2 * p.M) NF_THROW("index file has invalid links");
      get(L + 1, 4 * size_t(L[0]));
      get(x.vec(i), x.vec_bytes_);
      uint32_t lv;
      get(&lv, 4);
      if (lv > kMaxLevel) NF_THROW("index file has invalid level");
      x.upper_[i].resize(size_t(lv) * (p.M + 1));
      get(x.upper_[i].data(), x.upper_[i].size() * 4);
    }
    x.n_ = n;
    for (uint32_t i = 0; i < n; ++i) {  // every link must point at a node that exists on that level
      const uint32_t* L = x.links0(i);
      for (uint32_t j = 1; j <= L[0]; ++j) if (L[j] >= n) NF_THROW("index file has invalid links");
      for (int l = 1; l <= x.level(i); ++l) {
        const uint32_t* U = x.links(i, l);
        if (U[0] > p.M) NF_THROW("index file has invalid links");
        for (uint32_t j = 1; j <= U[0]; ++j) if (U[j] >= n || x.level(U[j]) < l) NF_THROW("index file has invalid links");
      }
      if (x.dead_[i]) ++x.removed_;
      else if (!x.by_label_.emplace(x.labels_[i], i).second) NF_THROW("index file has duplicate labels");
    }
    if (n) {
      if (h[9] >= n || int(h[10]) != x.level(h[9])) NF_THROW("index file has invalid entry point");
      x.entry_ = h[9];
      x.max_level_ = int(h[10]);
    }
    return x;
  }

 private:
  static constexpr uint32_t kNone = 0xffffffffu;
  static constexpr uint32_t kMagic = 0x4446524e;  // "NRFD"
  static constexpr uint32_t kVersion = 1;
  static constexpr uint32_t kMaxLevel = 16;
  using Cand = std::pair<float, uint32_t>;

  struct Free { void operator()(uint8_t* p) const { std::free(p); } };
  using Buffer = std::unique_ptr<uint8_t[], Free>;

  Params p_;
  kernels::Set k_;
  size_t n_ = 0, cap_ = 0, removed_ = 0, stride_ = 0, vec_off_ = 0, vec_bytes_ = 0;
  uint32_t entry_ = kNone;
  int max_level_ = 0;
  float lo_ = 0, step_ = 1;  // U8 code c stands for lo_ + c * step_
  Buffer data_;              // per node: [link count][2M links][vector], padded to 64 bytes
  std::vector<uint32_t> labels_;
  std::vector<uint8_t> dead_;
  std::vector<std::vector<uint32_t>> upper_;  // per node: one [count][M links] block per upper level
  std::unordered_map<uint32_t, uint32_t> by_label_;

  void layout() {
    vec_off_ = 4 * (1 + 2 * size_t(p_.M));
    vec_bytes_ = p_.storage == Storage::F32 ? size_t(p_.dim) * 4 : p_.dim;
    stride_ = (vec_off_ + vec_bytes_ + 63) / 64 * 64;
  }
  static Buffer allocate(size_t bytes) {
    void* p = std::aligned_alloc(64, std::max<size_t>(bytes, 64));
    if (!p) NF_THROW("out of memory");
    std::memset(p, 0, std::max<size_t>(bytes, 64));
    return Buffer(static_cast<uint8_t*>(p));
  }
  void reserve(size_t n) {
    if (n <= cap_) return;
    const size_t cap = cap_ == 0 ? n : std::max(n, cap_ + cap_ / 2);
    Buffer b = allocate(cap * stride_);
    if (n_) std::memcpy(b.get(), data_.get(), n_ * stride_);
    data_ = std::move(b);
    cap_ = cap;
    labels_.reserve(cap);
    dead_.reserve(cap);
    upper_.reserve(cap);
  }

  uint32_t* links0(uint32_t i) { return reinterpret_cast<uint32_t*>(data_.get() + i * stride_); }
  const uint32_t* links0(uint32_t i) const { return reinterpret_cast<const uint32_t*>(data_.get() + i * stride_); }
  uint32_t* links(uint32_t i, int l) { return l ? upper_[i].data() + size_t(l - 1) * (p_.M + 1) : links0(i); }
  const uint32_t* links(uint32_t i, int l) const { return l ? upper_[i].data() + size_t(l - 1) * (p_.M + 1) : links0(i); }
  uint8_t* vec(uint32_t i) { return data_.get() + i * stride_ + vec_off_; }
  const uint8_t* vec(uint32_t i) const { return data_.get() + i * stride_ + vec_off_; }
  int level(uint32_t i) const { return int(upper_[i].size() / (p_.M + 1)); }

  // Level drawn from a hash of the id, so builds are reproducible whatever the thread count.
  int random_level(uint32_t id) const {
    uint64_t z = (uint64_t(p_.seed) << 32 | id) + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const double u = (double(z >> 11) + 1) / 9007199254740993.0;
    return std::min(int(-std::log(u) / std::log(double(p_.M))), int(kMaxLevel));
  }

  // On unit vectors, squared L2 = 2 - 2 cos, so cosine search reuses the L2 kernels.
  const float* prepare(const float* x, std::vector<float>& tmp) const {
    if (p_.metric == Metric::L2) return x;
    double s = 0;
    for (uint32_t i = 0; i < p_.dim; ++i) s += double(x[i]) * x[i];
    const float inv = s > 0 ? float(1 / std::sqrt(s)) : 0.f;
    for (uint32_t i = 0; i < p_.dim; ++i) tmp[i] = x[i] * inv;
    return tmp.data();
  }

  // Picks the 8-bit range from a sample. Byte-valued data (such as pixels) is kept lossless;
  // otherwise the most extreme 0.1% at each end is clipped so outliers do not waste resolution.
  void fit_range(const float* x, size_t n) {
    std::vector<float> s, tmp(p_.dim);
    const size_t step = std::max<size_t>(1, n / 2000);
    bool bytes = p_.metric == Metric::L2;
    for (size_t i = 0; i < n; i += step) {
      const float* v = prepare(x + i * p_.dim, tmp);
      s.insert(s.end(), v, v + p_.dim);
    }
    if (bytes)
      for (size_t i = 0; i < n * p_.dim && bytes; ++i) bytes = x[i] >= 0 && x[i] <= 255 && x[i] == std::floor(x[i]);
    if (bytes) { lo_ = 0; step_ = 1; return; }
    const size_t cut = s.size() / 1000;
    std::nth_element(s.begin(), s.begin() + long(cut), s.end());
    lo_ = s[cut];
    std::nth_element(s.begin(), s.end() - 1 - long(cut), s.end());
    const float hi = *(s.end() - 1 - long(cut));
    step_ = hi > lo_ ? (hi - lo_) / 255.f : 1.f;
  }
  void encode(const float* x, uint8_t* out) const {
    if (p_.storage == Storage::F32) { std::memcpy(out, x, vec_bytes_); return; }
    for (uint32_t i = 0; i < p_.dim; ++i)
      out[i] = uint8_t(std::min(255.f, std::max(0.f, std::round((x[i] - lo_) / step_))));
  }
  float raw(const uint8_t* a, const uint8_t* b) const {
    return p_.storage == Storage::F32
               ? k_.f32(reinterpret_cast<const float*>(a), reinterpret_cast<const float*>(b), p_.dim)
               : float(k_.u8(a, b, p_.dim));
  }
  // Internal distance -> the one users see: squared L2, or 1 - cosine similarity.
  float real(float d) const {
    if (p_.storage == Storage::U8) d *= step_ * step_;
    return p_.metric == Metric::Cosine ? d * 0.5f : d;
  }

  struct Query {
    const Index& x;
    std::vector<float> code;  // float storage guarantees alignment for either element type
    const uint8_t* ptr;
    Query(const Index& idx, const float* q) : x(idx), code(idx.p_.dim) {
      std::vector<float> tmp(idx.p_.dim);
      idx.encode(idx.prepare(q, tmp), reinterpret_cast<uint8_t*>(code.data()));
      ptr = reinterpret_cast<const uint8_t*>(code.data());
    }
    Query(const Index& idx, uint32_t id) : x(idx), ptr(idx.vec(id)) {}
    float dist(uint32_t id) const { return x.raw(ptr, x.vec(id)); }
  };

  // ---- per-search scratch space, reused between searches
  struct Context {
    std::vector<uint16_t> seen;
    uint16_t epoch = 0;
    std::vector<uint32_t> nbrs;
    std::vector<Cand> frontier, best;  // heaps
    void begin(size_t n) {
      if (seen.size() < n) { seen.assign(n, 0); epoch = 0; }
      if (++epoch == 0) { std::fill(seen.begin(), seen.end(), uint16_t(0)); epoch = 1; }
      frontier.clear();
      best.clear();
    }
    bool mark(uint32_t i) { if (seen[i] == epoch) return false; seen[i] = epoch; return true; }
  };

#ifndef NF_SINGLE_THREADED
  struct Pool { std::mutex m; std::vector<std::unique_ptr<Context>> free; };
  std::unique_ptr<Pool> pool_{new Pool};
  std::unique_ptr<Context> context() const {
    std::lock_guard<std::mutex> g(pool_->m);
    if (pool_->free.empty()) return std::unique_ptr<Context>(new Context);
    auto c = std::move(pool_->free.back());
    pool_->free.pop_back();
    return c;
  }
  void give_back(std::unique_ptr<Context> c) const {
    std::lock_guard<std::mutex> g(pool_->m);
    pool_->free.push_back(std::move(c));
  }
  struct Lock {
    std::atomic<bool> f{false};
    void lock() { while (f.exchange(true, std::memory_order_acquire)) while (f.load(std::memory_order_relaxed)) std::this_thread::yield(); }
    void unlock() { f.store(false, std::memory_order_release); }
  };
  std::unique_ptr<Lock[]> node_locks_;  // exist only while add() runs
  std::mutex& entry_lock() { return pool_->m; }
#else
  mutable std::unique_ptr<Context> spare_;
  std::unique_ptr<Context> context() const { return spare_ ? std::move(spare_) : std::unique_ptr<Context>(new Context); }
  void give_back(std::unique_ptr<Context> c) const { spare_ = std::move(c); }
#endif

  void release(std::unique_ptr<Context> c, std::vector<Hit>& out, size_t k) const {
    std::sort_heap(c->best.begin(), c->best.end());
    out.resize(std::min(k, c->best.size()));
    for (size_t i = 0; i < out.size(); ++i) out[i] = {labels_[c->best[i].second], real(c->best[i].first)};
    give_back(std::move(c));
  }

  // Neighbour list of a node; copied under its lock while the graph is being built.
  const uint32_t* read(uint32_t id, int l, bool building, std::vector<uint32_t>& buf) const {
    const uint32_t* L = links(id, l);
#ifndef NF_SINGLE_THREADED
    if (building) {
      std::lock_guard<Lock> g(node_locks_[id]);
      buf.assign(L, L + 1 + L[0]);
      return buf.data();
    }
#endif
    (void)building; (void)buf;
    return L;
  }
  void prefetch(uint32_t id) const {
#if defined(__GNUC__) && !defined(__wasm__)
    const uint8_t* v = vec(id);
    for (size_t o = 0; o < std::min<size_t>(vec_bytes_, 256); o += 64) __builtin_prefetch(v + o);
#else
    (void)id;
#endif
  }

  void greedy(const Query& q, uint32_t& cur, float& d, int l, size_t& evals, bool building) const {
    std::vector<uint32_t> buf;
    for (bool moved = true; moved;) {
      moved = false;
      const uint32_t* L = read(cur, l, building, buf);
      const uint32_t c = L[0];
      uint32_t next = cur;
      for (uint32_t j = 1; j <= c; ++j) {
        const float e = q.dist(L[j]);
        ++evals;
        if (e < d) { d = e; next = L[j]; moved = true; }
      }
      cur = next;
    }
  }

  // Best-first search over one level. ctx.best ends as a max-heap of the ef closest nodes.
  void beam(const Query& q, uint32_t start, float d0, size_t ef, int l, Context& c, size_t& evals,
            bool building, bool skip_dead) const {
    c.begin(n_);
    c.mark(start);
    const auto far_first = std::greater<Cand>();
    c.frontier.push_back({d0, start});
    if (!(skip_dead && dead_[start])) c.best.push_back({d0, start});
    while (!c.frontier.empty()) {
      const Cand cur = c.frontier.front();
      if (c.best.size() >= ef && cur.first > c.best.front().first) break;
      std::pop_heap(c.frontier.begin(), c.frontier.end(), far_first);
      c.frontier.pop_back();
      const uint32_t* L = read(cur.second, l, building, c.nbrs);
      const uint32_t cnt = L[0];
      for (uint32_t j = 1; j <= cnt; ++j) {
        if (j + 2 <= cnt) prefetch(L[j + 2]);
        const uint32_t nb = L[j];
        if (!c.mark(nb)) continue;
        const float d = q.dist(nb);
        ++evals;
        if (c.best.size() >= ef && d >= c.best.front().first) continue;
        c.frontier.push_back({d, nb});
        std::push_heap(c.frontier.begin(), c.frontier.end(), far_first);
        if (skip_dead && dead_[nb]) continue;
        c.best.push_back({d, nb});
        std::push_heap(c.best.begin(), c.best.end());
        if (c.best.size() > ef) { std::pop_heap(c.best.begin(), c.best.end()); c.best.pop_back(); }
      }
    }
  }

  // HNSW neighbour heuristic: keep a candidate only if it is closer to the node than to every
  // neighbour already kept. This spreads links in different directions and keeps clusters connected.
  void select(std::vector<Cand>& cands, size_t m) const {
    std::sort(cands.begin(), cands.end());
    size_t kept = 0;
    for (size_t i = 0; i < cands.size() && kept < m; ++i) {
      bool good = true;
      for (size_t j = 0; j < kept && good; ++j) good = raw(vec(cands[i].second), vec(cands[j].second)) >= cands[i].first;
      if (good) cands[kept++] = cands[i];
    }
    cands.resize(kept);
  }

  struct NodeGuard {
#ifndef NF_SINGLE_THREADED
    Lock& l;
    NodeGuard(Index& x, uint32_t i) : l(x.node_locks_[i]) { l.lock(); }
    ~NodeGuard() { l.unlock(); }
#else
    NodeGuard(Index&, uint32_t) {}
    ~NodeGuard() {}
#endif
    NodeGuard(const NodeGuard&) = delete;
  };

  void insert(uint32_t id, Context& ctx) {
    uint32_t cur;
    int top;
    {
#ifndef NF_SINGLE_THREADED
      std::lock_guard<std::mutex> g(entry_lock());
#endif
      cur = entry_;
      top = max_level_;
    }
    const int lv = level(id);
    const Query q(*this, id);
    size_t evals = 0;
    float d = q.dist(cur);
    for (int l = top; l > lv; --l) greedy(q, cur, d, l, evals, true);

    // Phase 1: find neighbours on every level. The node is still invisible to other threads.
    std::vector<std::vector<Cand>> chosen(size_t(std::min(lv, top)) + 1);
    for (int l = std::min(lv, top); l >= 0; --l) {
      beam(q, cur, d, p_.ef_construction, l, ctx, evals, true, false);
      auto& c = chosen[size_t(l)];
      c = ctx.best;
      select(c, p_.M);
      if (!c.empty()) { cur = c[0].second; d = c[0].first; }
    }
    // Phase 2: write the node's own links on all levels, so it is complete before it is reachable.
    for (size_t l = 0; l < chosen.size(); ++l) {
      NodeGuard g(*this, id);
      uint32_t* L = links(id, int(l));
      L[0] = uint32_t(chosen[l].size());
      for (size_t j = 0; j < chosen[l].size(); ++j) L[j + 1] = chosen[l][j].second;
    }
    // Phase 3: publish it by linking back. Only one node lock is ever held, so no deadlock.
    std::vector<Cand> pool;
    for (size_t l = 0; l < chosen.size(); ++l) {
      const uint32_t cap = l ? p_.M : 2 * p_.M;
      for (const Cand& c : chosen[l]) {
        NodeGuard g(*this, c.second);
        uint32_t* L = links(c.second, int(l));
        if (L[0] < cap) { L[++L[0]] = id; continue; }
        pool.assign(1, {c.first, id});
        for (uint32_t j = 1; j <= L[0]; ++j) pool.push_back({raw(vec(c.second), vec(L[j])), L[j]});
        select(pool, cap);
        L[0] = uint32_t(pool.size());
        for (size_t j = 0; j < pool.size(); ++j) L[j + 1] = pool[j].second;
      }
    }
    if (lv > top) {
#ifndef NF_SINGLE_THREADED
      std::lock_guard<std::mutex> g(entry_lock());
#endif
      if (lv > max_level_) { max_level_ = lv; entry_ = id; }
    }
  }

  void link_all(size_t from, size_t to, unsigned threads) {
#ifndef NF_SINGLE_THREADED
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    node_locks_.reset(new Lock[n_]);
    std::atomic<size_t> next{from};
    std::exception_ptr err;
    std::mutex err_lock;
    auto work = [&] {
      try {
        Context ctx;
        for (size_t i; (i = next++) < to;) insert(uint32_t(i), ctx);
      } catch (...) {
        std::lock_guard<std::mutex> g(err_lock);
        err = std::current_exception();
      }
    };
    std::vector<std::thread> ts;
    for (unsigned t = 1; t < threads; ++t) ts.emplace_back(work);
    work();
    for (auto& t : ts) t.join();
    node_locks_.reset();
    if (err) std::rethrow_exception(err);
#else
    (void)threads;
    Context ctx;
    for (size_t i = from; i < to; ++i) insert(uint32_t(i), ctx);
#endif
  }

  static uint64_t checksum(const uint8_t* p, size_t n) {  // FNV-1a, 8 bytes at a time
    uint64_t h = 0xcbf29ce484222325ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; std::memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001b3ull; h ^= h >> 32; }
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
  }
};

}  // namespace nearfield
