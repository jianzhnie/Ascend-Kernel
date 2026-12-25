#include <ATen/ops/empty.h>
#include <c10/core/GradMode.h>
#include <cstdlib>
#include <string_view>
#include <torch/csrc/profiler/orchestration/observer.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

namespace {

using TileLang = void (*)(uint8_t*, uint8_t*, uint8_t*, int64_t, int64_t, int64_t, aclrtStream);
using Cube = int (*)(void*, uint32_t, uint8_t*, uint8_t*, uint8_t*, uint32_t,
                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

// Unsupported inputs go back through the public layout, gradient and error paths.
py::object geometry(const at::Tensor& left, const at::Tensor& right) {
    const auto type = left.scalar_type();
    if (left.device().type() != at::kPrivateUse1 || left.device() != right.device() ||
        left.dim() != 2 || right.dim() != 2 || left.size(1) != right.size(0) ||
        !left.numel() || !right.numel() || !left.is_contiguous() || !right.is_contiguous() ||
        type != right.scalar_type() || (type != at::kHalf && type != at::kBFloat16 && type != at::kFloat) ||
        (c10::GradMode::is_enabled() && (left.requires_grad() || right.requires_grad())) ||
        left.get_device() != c10_npu::current_device() ||
        (reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr())) % 16) {
        return py::none();
    }
    return py::make_tuple(left.size(0), right.size(1), left.size(1),
                          left.get_device(), static_cast<int>(type));
}

py::tuple find_plan(const at::Tensor& left, const at::Tensor& right, const py::dict& plans) {
    auto key = geometry(left, right);
    if (key.is_none()) {
        return py::tuple();
    }
    PyObject* plan = PyDict_GetItemWithError(plans.ptr(), key.ptr());
    if (!plan && PyErr_Occurred()) {
        throw py::error_already_set();
    }
    return plan ? py::reinterpret_borrow<py::tuple>(plan) : py::tuple();
}

at::Tensor cube(const at::Tensor& left, const at::Tensor& right, uintptr_t entry,
                uint32_t blocks, uint32_t type, uint32_t tileRows) {
    const auto rows = left.size(0), columns = right.size(1), depth = left.size(1);
    auto output = at::empty({rows, columns}, left.options());
    auto stream = c10_npu::getCurrentNPUStream(left.get_device()).stream(false);
    // The output belongs to this stream. Capture its address, not the tensor:
    // discarded results can reuse storage in submission order on this stream.
    auto target = static_cast<uint8_t*>(output.data_ptr());
    at_npu::native::OpCommand::RunOpApiV2("AscendKernelCube", [=]() {
        return reinterpret_cast<Cube>(entry)(
            stream, blocks, static_cast<uint8_t*>(left.data_ptr()), static_cast<uint8_t*>(right.data_ptr()),
            target, 1, rows, columns, depth, type, tileRows);
    });
    return output;
}

at::Tensor launch_tilelang(const at::Tensor& left, const at::Tensor& right, uintptr_t entry,
                           int64_t first, int64_t second, int64_t third) {
    auto output = at::empty({left.size(0), right.size(1)}, left.options());
    auto stream = c10_npu::getCurrentNPUStream(left.get_device()).stream(false);
    // The output belongs to this stream. Capture its address, not the tensor:
    // discarded results can reuse storage in submission order on this stream.
    auto target = static_cast<uint8_t*>(output.data_ptr());
    at_npu::native::OpCommand::RunOpApiV2("AscendKernelTileLang", [=]() {
        reinterpret_cast<TileLang>(entry)(
            static_cast<uint8_t*>(left.data_ptr()), static_cast<uint8_t*>(right.data_ptr()),
            target, first, second, third, stream);
        return static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
    });
    return output;
}

py::object tilelang(const at::Tensor& left, const at::Tensor& right, const py::dict& plans) {
    auto plan = find_plan(left, right, plans);
    if (plan.size() == 0) {
        return py::none();
    }
    const auto entry = plan[0].cast<uintptr_t>();
    const auto first = plan[1].cast<int64_t>();
    const auto second = plan[2].cast<int64_t>();
    const auto third = plan[3].cast<int64_t>();
    return py::cast(launch_tilelang(left, right, entry, first, second, third));
}

// Keep Triton's own generated launcher in charge of its workspace and task queue.
py::object triton(const at::Tensor& left, const at::Tensor& right, const py::dict& plans) {
    const char* debug = std::getenv("TRITON_DEBUG");
    if ((debug && std::string_view(debug) == "1") || torch::profiler::impl::profilerEnabled()) {
        return py::none();
    }
    auto plan = find_plan(left, right, plans);
    if (plan.size() == 0) {
        return py::none();
    }
    auto run = plan[0];
    auto function = plan[1];
    auto metadata = plan[2];
    auto blocks = plan[3];
    auto output = at::empty({left.size(0), right.size(1)}, left.options());
    auto stream = c10_npu::getCurrentNPUStream(left.get_device()).stream(false);
    run(blocks, 1, 1, reinterpret_cast<uintptr_t>(stream), function, metadata, py::none(), py::none(),
        py::none(), reinterpret_cast<uintptr_t>(left.data_ptr()), reinterpret_cast<uintptr_t>(right.data_ptr()),
        reinterpret_cast<uintptr_t>(output.data_ptr()));
    return py::cast(std::move(output));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("geometry", &geometry);
    module.def("cube", &cube);
    module.def("launch_tilelang", &launch_tilelang);
    module.def("tilelang", &tilelang);
    module.def("triton", &triton);
}
