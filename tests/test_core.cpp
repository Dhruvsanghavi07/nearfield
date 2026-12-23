// Dependency-free C++ tests. CI also runs these under ASan/UBSan and TSan.
#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include "../include/nearfield.hpp"
using namespace nearfield;
#undef assert
#define assert(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static std::vector<float> clustered(size_t n, size_t dim, unsigned seed) {
  std::mt19937 g(seed), c(7);
  std::normal_distribution<float> z;
  std::vector<float> centers(20 * dim), x(n * dim);
  for (auto& v : centers) v = 3 * z(c);
  z.reset();
  for (size_t i = 0; i < n; ++i) { size_t k = g() % 20; for (size_t j = 0; j < dim; ++j) x[i * dim + j] = centers[k * dim + j] + z(g); }
  return x;
}
static double recall(const Index& ix, const std::vector<float>& q, size_t dim, size_t ef) {
  size_t hit = 0, nq = q.size() / dim;
  for (size_t i = 0; i < nq; ++i) {
    std::set<uint32_t> truth;
    for (auto& h : ix.exact(&q[i * dim], 10)) truth.insert(h.label);
    for (auto& h : ix.search(&q[i * dim], 10, ef)) hit += truth.count(h.label);
  }
  return double(hit) / double(nq * 10);
}
template <class F> static bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

int main() {
  // Every kernel must agree with the scalar one at every length, including odd tails.
  auto k = kernels::best();
  std::mt19937 g(1);
  for (size_t n = 1; n <= 130; ++n) {
    std::vector<float> a(n), b(n); std::vector<uint8_t> c(n), d(n);
    for (size_t i = 0; i < n; ++i) { a[i] = float(g() % 1000) / 100; b[i] = float(g() % 1000) / 100; c[i] = uint8_t(g()); d[i] = uint8_t(g()); }
    assert(std::fabs(k.f32(a.data(), b.data(), n) - kernels::l2_f32_scalar(a.data(), b.data(), n)) < 0.05f);
    assert(k.u8(c.data(), d.data(), n) == kernels::l2_u8_scalar(c.data(), d.data(), n));
#if NF_X86
    if (__builtin_cpu_supports("avx2")) {
      assert(std::fabs(kernels::l2_f32_avx2(a.data(), b.data(), n) - kernels::l2_f32_scalar(a.data(), b.data(), n)) < 0.05f);
      assert(kernels::l2_u8_avx2(c.data(), d.data(), n) == kernels::l2_u8_scalar(c.data(), d.data(), n));
    }
#endif
  }
  const size_t dim = 24, n = 4000;
  auto x = clustered(n, dim, 1), q = clustered(100, dim, 2);
  for (Metric m : {Metric::L2, Metric::Cosine})
    for (Storage s : {Storage::F32, Storage::U8}) {
      Params p; p.dim = dim; p.metric = m; p.storage = s; p.ef_construction = 100;
      Index ix(p);
      ix.add(x.data(), n / 2, nullptr, 4);           // concurrent build
      ix.add(&x[n / 2 * dim], n - n / 2, nullptr, 4);  // and growth of an existing graph
      const double r = recall(ix, q, dim, 80);
      std::printf("metric %d storage %d recall@10 %.3f\n", int(m), int(s), r);
      assert(r > 0.97);
      auto before = ix.search(q.data(), 10, 80);
      ix.reorder();
      assert(std::fabs(recall(ix, q, dim, 80) - r) < 0.01);
      auto bytes = ix.serialize();
      Index back = Index::deserialize(bytes.data(), bytes.size());
      auto after = back.search(q.data(), 10, 80);
      assert(after.size() == before.size());
      for (size_t i = 0; i < after.size(); ++i) assert(std::fabs(after[i].distance - before[i].distance) < 1e-3f);
      for (size_t at = 0; at < bytes.size(); at += bytes.size() / 50) {  // any flipped byte is rejected
        auto bad = bytes; bad[at] ^= 0x5a;
        assert(throws([&] { Index::deserialize(bad.data(), bad.size()); }));
      }
      assert(throws([&] { Index::deserialize(bytes.data(), bytes.size() / 2); }));
      const uint32_t gone = before[0].label;
      assert(ix.remove(gone) && !ix.remove(gone) && ix.live() == n - 1);
      for (auto& h : ix.search(q.data(), 10, 80)) assert(h.label != gone);
    }
  Params p; p.dim = 2;
  Index e(p);
  float v[4] = {0, 0, 1, 1};
  assert(e.search(v, 5).empty() && e.exact(v, 5).empty());
  e.add(v, 2);
  assert(e.search(v, 5).size() == 2 && e.search(v, 5)[0].label == 0);
  uint32_t dup[2] = {9, 9};
  assert(throws([&] { e.add(v, 2, dup); }) && throws([&] { e.add(v, 1, std::vector<uint32_t>{1}.data()); }) && e.size() == 2);
  float nan[2] = {NAN, 0};
  assert(throws([&] { e.add(nan, 1); }));
  std::vector<std::thread> ts;  // concurrent searches
  Params pp; pp.dim = dim; Index shared(pp); shared.add(x.data(), n);
  for (int t = 0; t < 4; ++t) ts.emplace_back([&] { for (size_t i = 0; i < 100; ++i) assert(shared.search(&q[i * dim], 10).size() == 10); });
  for (auto& t : ts) t.join();
  std::printf("all tests passed (kernel: %s)\n", k.name);
}
