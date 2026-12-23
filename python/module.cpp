// Python bindings. Arrays are validated here; the GIL is released during heavy work.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <fstream>
#include "../include/nearfield.hpp"
namespace py = pybind11;
using namespace nearfield;
using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;

static size_t rows(const F32& x, const Index& ix) {
  if (x.ndim() != 2 || size_t(x.shape(1)) != ix.params().dim)
    throw py::value_error("expected an array of shape (n, " + std::to_string(ix.params().dim) + ")");
  return size_t(x.shape(0));
}

template <class F>
static py::tuple batch(const Index& ix, const F32& q, size_t k, unsigned threads, F one) {
  const size_t n = rows(q, ix);
  if (k == 0) throw py::value_error("k must be positive");
  py::array_t<int64_t> labels({n, k});
  py::array_t<float> dists({n, k});
  int64_t* L = labels.mutable_data();
  float* D = dists.mutable_data();
  const float* Q = q.data();
  {
    py::gil_scoped_release nogil;
    if (!threads) threads = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next{0};
    auto work = [&] {
      for (size_t i; (i = next++) < n;) {
        auto hits = one(Q + i * ix.params().dim);
        for (size_t j = 0; j < k; ++j) {  // short results are padded with -1 / inf
          L[i * k + j] = j < hits.size() ? int64_t(hits[j].label) : -1;
          D[i * k + j] = j < hits.size() ? hits[j].distance : std::numeric_limits<float>::infinity();
        }
      }
    };
    std::vector<std::thread> ts;
    for (unsigned t = 1; t < threads; ++t) ts.emplace_back(work);
    work();
    for (auto& t : ts) t.join();
  }
  return py::make_tuple(labels, dists);
}

PYBIND11_MODULE(nearfield, m) {
  m.doc() = "Approximate nearest-neighbour search (HNSW) in C++";
  py::class_<Index>(m, "Index")
      .def(py::init([](uint32_t dim, const std::string& metric, const std::string& storage, uint32_t M, uint32_t efc, uint32_t seed) {
             Params p;
             p.dim = dim; p.M = M; p.ef_construction = efc; p.seed = seed;
             if (metric == "cosine") p.metric = Metric::Cosine;
             else if (metric != "l2") throw py::value_error("metric must be 'l2' or 'cosine'");
             if (storage == "u8") p.storage = Storage::U8;
             else if (storage != "f32") throw py::value_error("storage must be 'f32' or 'u8'");
             return new Index(p);
           }),
           py::arg("dim"), py::arg("metric") = "l2", py::arg("storage") = "f32", py::arg("M") = 16,
           py::arg("ef_construction") = 200, py::arg("seed") = 42)
      .def("add", [](Index& ix, F32 x, py::object labels, unsigned threads) {
             const size_t n = rows(x, ix);
             std::vector<uint32_t> ls;
             if (!labels.is_none()) {
               ls = labels.cast<std::vector<uint32_t>>();
               if (ls.size() != n) throw py::value_error("labels must have one entry per vector");
             }
             const float* p = x.data();
             py::gil_scoped_release nogil;
             ix.add(p, n, ls.empty() ? nullptr : ls.data(), threads);
           }, py::arg("vectors"), py::arg("labels") = py::none(), py::arg("threads") = 0)
      .def("search", [](const Index& ix, F32 q, size_t k, size_t ef, unsigned threads) {
             return batch(ix, q, k, threads, [&](const float* v) { return ix.search(v, k, ef); });
           }, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("threads") = 0)
      .def("exact", [](const Index& ix, F32 q, size_t k, unsigned threads) {
             return batch(ix, q, k, threads, [&](const float* v) { return ix.exact(v, k); });
           }, py::arg("queries"), py::arg("k") = 10, py::arg("threads") = 0)
      .def("get", [](const Index& ix, uint32_t label) {
             auto v = ix.get(label);
             return py::array_t<float>(py::ssize_t(v.size()), v.data());
           }, py::arg("label"))
      .def("remove", &Index::remove, py::arg("label"))
      .def("reorder", &Index::reorder, py::call_guard<py::gil_scoped_release>())
      .def("save", [](const Index& ix, const std::string& path) {
             auto b = ix.serialize();
             const std::string tmp = path + ".tmp";  // write then rename, so a crash cannot leave half a file
             std::ofstream f(tmp, std::ios::binary);
             f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
             f.close();
             if (!f || std::rename(tmp.c_str(), path.c_str())) throw std::runtime_error("could not write " + path);
           }, py::arg("path"))
      .def_static("load", [](const std::string& path) {
             std::ifstream f(path, std::ios::binary);
             if (!f) throw std::runtime_error("could not open " + path);
             std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
             return Index::deserialize(reinterpret_cast<const uint8_t*>(b.data()), b.size());
           }, py::arg("path"))
      .def("labels", [](const Index& ix) { return py::array_t<uint32_t>(py::ssize_t(ix.size()), ix.labels().data()); })
      .def("__len__", &Index::live)
      .def_property_readonly("memory_bytes", &Index::memory_bytes)
      .def_property_readonly("kernel", &Index::kernel);
}
