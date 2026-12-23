// WebAssembly entry points for the browser demo: load an index, then search it by node number.
#define NF_SINGLE_THREADED
#include "../include/nearfield.hpp"
using namespace nearfield;

static std::unique_ptr<Index> ix;
static std::vector<Hit> hits;
static size_t evaluated;

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

EXPORT(nf_alloc) uint8_t* nf_alloc(size_t n) { return static_cast<uint8_t*>(std::malloc(n)); }
EXPORT(nf_free) void nf_free(uint8_t* p) { std::free(p); }
EXPORT(nf_load) uint32_t nf_load(const uint8_t* p, size_t n) {
  ix.reset(new Index(Index::deserialize(p, n)));
  return uint32_t(ix->size());
}
EXPORT(nf_search) uint32_t nf_search(const float* q, uint32_t k, uint32_t ef) {
  hits = ix->search(q, k, ef, &evaluated);
  return uint32_t(hits.size());
}
EXPORT(nf_exact) uint32_t nf_exact(const float* q, uint32_t k) {
  hits = ix->exact(q, k);
  return uint32_t(hits.size());
}
EXPORT(nf_hits) const Hit* nf_hits() { return hits.data(); }
EXPORT(nf_evaluated) uint32_t nf_evaluated() { return uint32_t(evaluated); }
EXPORT(nf_get) const float* nf_get(uint32_t label) {
  static std::vector<float> v;
  v = ix->get(label);
  return v.data();
}
