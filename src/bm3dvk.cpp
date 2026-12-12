/*
Copyright (C) 2026  Holy Wu

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>
#include <VSVulkan4.h>

#include "dct_codelets.h"
#include "shaders.h"

namespace {

using namespace std::string_literals;
using namespace std::string_view_literals;

constexpr int errorSize = 1024;
constexpr int maxPlanes = 3;
constexpr int maxRadius = 16;
constexpr int maxBlockSize = 64;
constexpr int maxGroupSize = 256;
constexpr int maxDimension = 65536; // block positions are packed as two 16-bit coordinates
constexpr int imageTile = 16;
constexpr int bmSubgroupsPreferred = 4;
constexpr int bmChunkMax = 2048;
constexpr int bmHalfSelectMinChunk = 512; // smallest chunk whose plan selects both sides of a predictive step at once (measured)
// Candidate rows per lane in the blockMatch kernel when searches take several chunks: NY_FULL of the full search is bmItemRows, NY_PS of predictive searches
// bmPredictiveItemRows for groups larger than bmSmallGroup and bmItemRows otherwise (measured best); both are 1 for search steps of a block or more. In a
// single chunk itemShape chooses them, and the columns of the full search's items: at most bmItemColsMax, and bmItemCandidatesMax candidates per item.
constexpr int bmItemRows = 4;
constexpr int bmPredictiveItemRows = 2;
constexpr int bmSmallGroup = 8;
constexpr int bmItemRowsMax = 6;
constexpr int bmItemColsMax = 4;
constexpr int bmItemCandidatesMax = 12;
// Most rows per item of a predictive search in a single chunk: more leave too few registers, which the driver makes up for with spills (measured).
constexpr int bmPredictiveItemRowsMax = 8;
// Least squared distance between the positions of a lane's slots in a spatial search keyed by slot, which pads its rows for it.
constexpr int bmSpatialLaneSpacing = 10;
// Cost of a window load relative to a distance FMA in the full and the predictive searches (measured).
constexpr double bmFullLoadCost = 2.0;
constexpr double bmPredictiveLoadCost = 4.0;
constexpr int bmRefInRegsMax = 8; // largest block size whose reference block the blockMatch kernel holds in registers
constexpr int bmCorrelationMinBlock = 9; // smallest block size whose distances take the correlation form (measured with a shared memory reference)
constexpr int filterWorkgroupMin = 64;
constexpr int filterWorkgroupMax = 256;
constexpr int filterWorkgroupLimit = 512; // largest workgroup the filter grows to for filterWarpsTarget
constexpr int filterWarpsTarget = 12;     // warps per SM the filter workgroups should keep busy (measured)
constexpr int filterTileRefs = 4;
constexpr int filterSpatialTileRefs = 2; // tile side of spatial plans without an accumulation tile (measured)
constexpr double filterTileGain = 10.0;   // least ratio of estimates accumulated in a tile to the tile's area (measured)
constexpr int64_t filterTileWorkgroups = 3; // least workgroups per SM a tile may leave where more would run without it
constexpr int64_t filterTileWorkgroupsBasic = 2; // the same for basic estimates, without a reference group (measured)
constexpr int filterPaddedSizedGroup = 16; // largest group whose permuted layout keeps the workgroup size of the padded one (measured)
constexpr int filterTemporalWideGroup = 16; // smallest single precision basic temporal group whose workgroup doubles (measured)
constexpr uint32_t preferredSubgroupSize = 32;
constexpr uint32_t appleVendorId = 0x106B;
constexpr int64_t globalGroupBudget = int64_t{128} << 20;
constexpr int64_t matchBudget = int64_t{256} << 20;
constexpr uint32_t maxBindings = 7;
constexpr int64_t countBytes = sizeof(uint32_t);
constexpr int64_t accPlanes = 2; // numerator and denominator per pixel
constexpr int64_t accBytes = static_cast<int64_t>(sizeof(float)) * accPlanes;

// Descriptor bindings, as declared by the kernels in shaders.h.
constexpr uint32_t bindIn = 0;
constexpr uint32_t bindOut = 1;
constexpr uint32_t bindSrcWindow = 2;
constexpr uint32_t bindWindow = 0;
constexpr uint32_t bindMatches = 1;
constexpr uint32_t bindCounts = 2;
constexpr uint32_t bindFilterSrc = 0;
constexpr uint32_t bindFilterRef = 1;
constexpr uint32_t bindFilterMatches = 2;
constexpr uint32_t bindFilterCounts = 3;
constexpr uint32_t bindFilterAcc = 4;
constexpr uint32_t bindFilterScratch = 5;
constexpr uint32_t bindFilterCos = 6;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error{"BM3D: " + message};
}

std::string replaceAll(std::string text, std::string_view from, std::string_view to) {
    for (auto pos = text.find(from); pos != std::string::npos; pos = text.find(from, pos + to.size()))
        text.replace(pos, from.size(), to);
    return text;
}

int divCeil(int a, int b) {
    return (a + b - 1) / b;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Owners of VapourSynth and Vulkan objects

struct NodeDeleter {
    const VSAPI* vsapi{};
    void operator()(VSNode* node) const noexcept { vsapi->freeNode(node); }
};
using NodePtr = std::unique_ptr<VSNode, NodeDeleter>;

struct FrameDeleter {
    const VSAPI* vsapi{};
    void operator()(const VSFrame* frame) const noexcept { vsapi->freeFrame(frame); }
};
using FramePtr = std::unique_ptr<const VSFrame, FrameDeleter>;
using OutFramePtr = std::unique_ptr<VSFrame, FrameDeleter>;

struct ShaderDeleter {
    const VSVULKANAPI* vkapi{};
    void operator()(VSGPUShader* shader) const noexcept { vkapi->freeGPUShader(shader); }
};
using ShaderPtr = std::unique_ptr<VSGPUShader, ShaderDeleter>;

struct BufferDeleter {
    const VSVULKANAPI* vkapi{};
    void operator()(VSGPUBuffer* buffer) const noexcept { vkapi->destroyGPUBuffer(buffer); }
};
using BufferPtr = std::unique_ptr<VSGPUBuffer, BufferDeleter>;

struct PoolDeleter {
    const VSVULKANAPI* vkapi{};
    void operator()(VSGPUExecPool* pool) const noexcept { vkapi->freeGPUExecPool(pool); }
};
using PoolPtr = std::unique_ptr<VSGPUExecPool, PoolDeleter>;

template <typename Handle, auto destroy>
class VkOwner {
public:
    VkOwner() = default;
    VkOwner(VkDevice device, const VSVulkanFunctions& vk, Handle handle) noexcept : device_{device}, vk_{&vk}, handle_{handle} {}
    VkOwner(const VkOwner&) = delete;
    VkOwner& operator=(const VkOwner&) = delete;
    VkOwner(VkOwner&& other) noexcept : device_{other.device_}, vk_{other.vk_}, handle_{std::exchange(other.handle_, VK_NULL_HANDLE)} {}
    VkOwner& operator=(VkOwner&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = other.device_;
            vk_ = other.vk_;
            handle_ = std::exchange(other.handle_, VK_NULL_HANDLE);
        }
        return *this;
    }
    ~VkOwner() { reset(); }

    Handle get() const noexcept { return handle_; }

private:
    void reset() noexcept {
        if (handle_ != VK_NULL_HANDLE)
            (vk_->*destroy)(device_, std::exchange(handle_, VK_NULL_HANDLE), nullptr);
    }

    VkDevice device_{VK_NULL_HANDLE};
    const VSVulkanFunctions* vk_{};
    Handle handle_{VK_NULL_HANDLE};
};

using SetLayoutOwner = VkOwner<VkDescriptorSetLayout, &VSVulkanFunctions::vkDestroyDescriptorSetLayout>;
using PipelineLayoutOwner = VkOwner<VkPipelineLayout, &VSVulkanFunctions::vkDestroyPipelineLayout>;
using PipelineOwner = VkOwner<VkPipeline, &VSVulkanFunctions::vkDestroyPipeline>;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Device

struct Gpu {
    const VSVULKANAPI* vkapi{};
    const VSVulkanFunctions* vk{};
    VSVulkanCoreHandles handles{};
    bool nvidiaDriver{};
    bool llvmpipeDriver{};
    bool fp16Math{};
    std::vector<uint32_t> fp16DenormPreserve; // widths of the DenormPreserve modes kernels of half precision input declare
    std::vector<uint32_t> fp16RoundingRTE; // widths of the RoundingModeRTE modes kernels of half precision input declare
    bool floatAtomics{};
    bool clusteredOps{};
    bool pinSubgroup{};
    uint32_t subgroupSize{};
    int maxWorkgroup{};
    int64_t maxSharedMemory{};
    int maxGroupCountX{};
    int64_t maxStorageRange{};
    uint32_t maxStorageBuffers{};
    float timestampPeriod{};
    // Resolved only when profiling, where the core enabled pipeline executable properties.
    PFN_vkGetPipelineExecutablePropertiesKHR getPipelineExecutables{};
    PFN_vkGetPipelineExecutableStatisticsKHR getPipelineStatistics{};
};

bool hasDeviceExtension(const Gpu& gpu, std::string_view name) {
    uint32_t count{};
    if (gpu.vk->vkEnumerateDeviceExtensionProperties(gpu.handles.physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS)
        fail("failed to enumerate device extensions");
    std::vector<VkExtensionProperties> extensions(count);
    if (gpu.vk->vkEnumerateDeviceExtensionProperties(gpu.handles.physicalDevice, nullptr, &count, extensions.data()) != VK_SUCCESS)
        fail("failed to enumerate device extensions");
    return std::ranges::any_of(extensions, [name](const VkExtensionProperties& e) { return name == e.extensionName; });
}

// Whether the environment variable `name` is set to anything but empty or 0.
bool envFlag(const char* name) {
    const char* value = std::getenv(name);
    return value && *value && std::string_view{value} != "0";
}

// Profiling times every dispatch and fill (see KernelTimer) and logs the statistics of every kernel: enabled by the environment variable BM3DVK_PROFILE set to
// anything but empty or 0.
bool profilingRequested() {
    return envFlag("BM3DVK_PROFILE");
}

Gpu queryGpu(VSCore* core, const VSAPI& vsapi) {
    Gpu gpu{.vkapi = vsapi.getVulkanAPI()};
    std::array<char, errorSize> err{};
    if (gpu.vkapi->getVulkanHandles(core, &gpu.handles, err.data(), errorSize))
        fail(err.data());
    gpu.vk = gpu.vkapi->getVulkanFunctions(core, err.data(), errorSize);
    if (!gpu.vk)
        fail(err.data());

    VkPhysicalDeviceVulkan11Properties props11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties props12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, .pNext = &props11};
    VkPhysicalDeviceVulkan13Properties props13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES, .pNext = &props12};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &props13};
    gpu.vk->vkGetPhysicalDeviceProperties2(gpu.handles.physicalDevice, &props);

    const bool atomicFloatExtension = hasDeviceExtension(gpu, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                                .pNext = atomicFloatExtension ? &atomicFloat : nullptr};
    VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features12};
    gpu.vk->vkGetPhysicalDeviceFeatures2(gpu.handles.physicalDevice, &features);

    // Unless pinned, kernels built for SPIR-V 1.6 run at any subgroup size from the minimum to the maximum. Apple GPUs, which MoltenVK cannot pin, run compute
    // shaders in SIMD groups of the maximum it reports, 32 lanes.
    gpu.pinSubgroup = (props13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    if (!gpu.pinSubgroup && props13.minSubgroupSize != props13.maxSubgroupSize && props.properties.vendorID != appleVendorId)
        fail("the device cannot pin the subgroup size of compute shaders");
    constexpr VkSubgroupFeatureFlags subgroupOps = VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if ((props11.subgroupSupportedOperations & subgroupOps) != subgroupOps)
        fail("the device lacks subgroup arithmetic, ballot or shuffle operations");

    const VkPhysicalDeviceLimits& limits = props.properties.limits;
    // BM3DVK_FALLBACK, set as BM3DVK_PROFILE is, takes the paths of a device without float atomics or half precision math, off the NVIDIA driver and with a
    // small workgroup count, so that tests can check them on any device.
    const bool fallback = envFlag("BM3DVK_FALLBACK");
    gpu.nvidiaDriver = props12.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY && !fallback;
    // Layered drivers forwarding to llvmpipe (Venus, gfxstream) report their own driver ID but keep its name in the device name.
    gpu.llvmpipeDriver =
        props12.driverID == VK_DRIVER_ID_MESA_LLVMPIPE || std::string_view{props.properties.deviceName}.find("llvmpipe") != std::string_view::npos;
    // Half precision groups are prescaled far down (see filterGroup), which takes dark and near-neutral samples into the subnormal range: kernels keep them by
    // DenormPreserve for 16-bit floats, and for the widths the driver ties to them: 64-bit (AMD) or all (Mali on panvk). A device that cannot preserve them
    // filters in single precision. NVIDIA keeps them without the mode, its default is as close to the CPU implementation, and the mode costs its filter about
    // 3% (RTX 4060 Ti, RGBH final vn).
    const auto tiedWidths = [](VkShaderFloatControlsIndependence independence, VkBool32 f16, VkBool32 f32, VkBool32 f64) {
        std::vector<std::pair<uint32_t, VkBool32>> tied{{16, f16}};
        if (independence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE)
            tied.push_back({32, f32});
        if (independence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL)
            tied.push_back({64, f64});
        std::vector<uint32_t> widths;
        if (std::ranges::all_of(tied, [](const auto& t) { return t.second == VK_TRUE; }))
            for (const auto& t : tied)
                widths.push_back(t.first);
        return widths;
    };
    if (!gpu.nvidiaDriver)
        gpu.fp16DenormPreserve = tiedWidths(props12.denormBehaviorIndependence, props12.shaderDenormPreserveFloat16, props12.shaderDenormPreserveFloat32,
                                            props12.shaderDenormPreserveFloat64);
    // Half precision results round to nearest even, as the CPU implementation's are quantized, where the device can declare it: its default rounding is
    // implementation-defined.
    gpu.fp16RoundingRTE = tiedWidths(props12.roundingModeIndependence, props12.shaderRoundingModeRTEFloat16, props12.shaderRoundingModeRTEFloat32,
                                     props12.shaderRoundingModeRTEFloat64);
    gpu.fp16Math = !fallback && features12.shaderFloat16 == VK_TRUE &&
                   (gpu.nvidiaDriver ? props12.shaderDenormPreserveFloat16 == VK_TRUE : !gpu.fp16DenormPreserve.empty());
    gpu.floatAtomics = !fallback && atomicFloat.shaderBufferFloat32AtomicAdd == VK_TRUE;
    gpu.clusteredOps = (props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
    gpu.subgroupSize = gpu.pinSubgroup ? std::clamp(preferredSubgroupSize, props13.minSubgroupSize, props13.maxSubgroupSize) : props13.maxSubgroupSize;
    // Single lane subgroups would share the elements the filter keeps their Wiener sums in (see statElem in shaders.h).
    if (gpu.subgroupSize < 2)
        fail("the device's subgroups are too small");
    gpu.maxWorkgroup = static_cast<int>(std::bit_floor(std::min<uint64_t>({limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0],
                                                                           uint64_t{props13.maxComputeWorkgroupSubgroups} * gpu.subgroupSize})));
    if (gpu.maxWorkgroup < static_cast<int>(gpu.subgroupSize))
        fail("the device's compute workgroups cannot hold a subgroup");
    gpu.maxSharedMemory = limits.maxComputeSharedMemorySize;
    // 64 workgroups make block matching and the filter stride over their grids at test sizes, as devices limited to 65535 (Adreno, Mali) do on large frames.
    gpu.maxGroupCountX = fallback ? 64 : static_cast<int>(std::min<uint32_t>(limits.maxComputeWorkGroupCount[0], std::numeric_limits<int>::max()));
    // Working buffers are created at the size they are bound with.
    gpu.maxStorageRange = static_cast<int64_t>(std::min<uint64_t>(limits.maxStorageBufferRange, props13.maxBufferSize));
    gpu.maxStorageBuffers = limits.maxPerStageDescriptorStorageBuffers;
    gpu.timestampPeriod = limits.timestampPeriod;

    if (profilingRequested() && hasDeviceExtension(gpu, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executableInfo{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 executableFeatures{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &executableInfo};
        gpu.vk->vkGetPhysicalDeviceFeatures2(gpu.handles.physicalDevice, &executableFeatures);
        if (executableInfo.pipelineExecutableInfo == VK_TRUE) {
            const VkDevice device = gpu.handles.device;
            gpu.getPipelineExecutables =
                reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(gpu.vk->vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
            gpu.getPipelineStatistics =
                reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(gpu.vk->vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
        }
    }
    return gpu;
}

struct GpuBuffer {
    BufferPtr owner;
    VkBuffer buffer{VK_NULL_HANDLE};
};

void checkBufferSize(const Gpu& gpu, int64_t size) {
    if (size > gpu.maxStorageRange)
        fail("a working buffer of " + std::to_string(size) + " bytes exceeds the device's storage buffer range");
}

// A device local storage buffer, also the destination of fills and copies.
GpuBuffer createBuffer(const Gpu& gpu, VSCore* core, int64_t size) {
    checkBufferSize(gpu, size);
    std::array<char, errorSize> err{};
    VSVulkanBufferInfo info{};
    BufferPtr owner{gpu.vkapi->createGPUBuffer(core, static_cast<VkDeviceSize>(size), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &info, err.data(), errorSize), {gpu.vkapi}};
    if (!owner)
        fail(err.data());
    return {std::move(owner), info.buffer};
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Parameters

enum class Profile { fast, lc, np, high, vn };

struct Params {
    bool wiener{};
    std::array<double, maxPlanes> sigma{};
    uint32_t activeMask{}; // the planes of positive sigma, which are filtered
    int radius{};
    int blockSize{};
    int blockStep{};
    int groupSize{};
    int bmRange{};
    int bmStep{};
    int psNum{};
    int psRange{};
    int psStep{};
    double thMSE{};
    double lambda{};
    int matrix{};
};

std::optional<Profile> parseProfile(std::string_view name) {
    constexpr std::array<std::pair<std::string_view, Profile>, 5> names{
        {{"fast", Profile::fast}, {"lc", Profile::lc}, {"np", Profile::np}, {"high", Profile::high}, {"vn", Profile::vn}}};
    for (const auto& [n, p] : names)
        if (n == name)
            return p;
    return std::nullopt;
}

int defaultRadius(Profile profile) {
    switch (profile) {
    case Profile::fast:
        return 1;
    case Profile::lc:
        return 2;
    case Profile::np:
        return 3;
    case Profile::high:
    case Profile::vn:
        return 4;
    }
    return 1;
}

// The profile defaults of BM3D_Para and, for temporal filtering, VBM3D_Para of the CPU implementation.
Params profileDefaults(Profile profile, bool wiener, bool temporal) {
    Params p{.wiener = wiener, .blockSize = 8, .blockStep = wiener ? 3 : 4, .groupSize = wiener ? 32 : 16, .bmRange = 16,
             .bmStep = 1, .lambda = wiener ? 0.0 : 2.7};
    switch (profile) {
    case Profile::fast:
        p.bmRange = 9;
        p.groupSize = 8;
        p.blockStep = wiener ? 7 : 8;
        break;
    case Profile::lc:
        p.bmRange = 9;
        p.blockStep = wiener ? 5 : 6;
        p.groupSize = wiener ? 16 : p.groupSize;
        break;
    case Profile::np:
        break;
    case Profile::high:
        p.blockStep = wiener ? 2 : 3;
        break;
    case Profile::vn:
        if (wiener) {
            p.blockSize = 11;
            p.blockStep = 6;
        } else {
            p.blockStep = 4;
            p.groupSize = 32;
            p.lambda = 2.8;
        }
        break;
    }
    if (!temporal)
        return p;

    p.groupSize = profile == Profile::vn ? 16 : 8;
    p.psNum = 2;
    p.psStep = 1;
    switch (profile) {
    case Profile::fast:
        p.bmRange = 7;
        p.psRange = wiener ? 5 : 4;
        break;
    case Profile::lc:
        p.bmRange = 9;
        p.psRange = wiener ? 5 : 4;
        break;
    case Profile::np:
    case Profile::vn:
        p.bmRange = 12;
        p.psRange = wiener ? 6 : 5;
        break;
    case Profile::high:
        p.bmRange = 16;
        p.psRange = wiener ? 8 : 7;
        break;
    }
    return p;
}

double defaultThMSE(Profile profile, bool wiener, double sigma) {
    if (wiener)
        return profile == Profile::vn ? 400.0 + sigma * 40.0 : 200.0 + sigma * 10.0;
    return profile == Profile::vn ? 1000.0 + sigma * 150.0 : 400.0 + sigma * 80.0;
}

constexpr int matrixUnspecified = 2;
constexpr int matrixOPP = 100;

// Matrix coefficients Kr, Kg, Kb as ColorMatrix_Parameter of the CPU implementation.
std::optional<std::array<double, 3>> matrixCoefficients(int matrix) {
    switch (matrix) {
    case 0:
        return std::array{0.0, 1.0, 0.0};
    case 1:
        return std::array{0.2126, 0.7152, 0.0722};
    case 4:
        return std::array{0.30, 0.59, 0.11};
    case 5:
    case 6:
        return std::array{0.299, 0.587, 0.114};
    case 7:
        return std::array{0.212, 0.701, 0.087};
    case 9:
    case 10:
        return std::array{0.2627, 0.6780, 0.0593};
    case matrixOPP:
        return std::array{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    default:
        return std::nullopt;
    }
}

// ColorMatrix_Default of the CPU implementation.
int defaultMatrix(int width, int height) {
    if (width > 2048 || height > 1536)
        return 9;
    if (width > 1024 || height > 576)
        return 1;
    return 6;
}

// Norms of the Y, U and V rows of the RGB -> YUV matrix, which scale sigma and th_mse to the matrix.
std::array<double, maxPlanes> matrixNorms(int matrix) {
    if (matrix == 0)
        return {1.0, 1.0, 1.0};
    if (matrix == matrixOPP)
        return {std::sqrt(1.0 / 3.0), std::sqrt(0.5), std::sqrt(6.0) / 4.0};
    const auto [kr, kg, kb] = *matrixCoefficients(matrix);
    const double normY = std::sqrt(kr * kr + kg * kg + kb * kb);
    const double normU = std::hypot(kr * 0.5 / (1.0 - kb), kg * 0.5 / (1.0 - kb), 0.5);
    const double normV = std::hypot(0.5, kg * 0.5 / (1.0 - kr), kb * 0.5 / (1.0 - kr));
    return {normY, normU, normV};
}

class ArgReader {
public:
    ArgReader(const VSMap& in, const VSAPI& vsapi) : in_{&in}, vsapi_{&vsapi} {}

    std::optional<int> integer(const char* key) const {
        int err{};
        const int v = vsapi_->mapGetIntSaturated(in_, key, 0, &err);
        if (err)
            return std::nullopt;
        return v;
    }

    std::optional<double> real(const char* key) const {
        int err{};
        const double v = vsapi_->mapGetFloat(in_, key, 0, &err);
        if (err)
            return std::nullopt;
        if (!std::isfinite(v))
            fail("\""s + key + "\" must be finite");
        return v;
    }

    int count(const char* key) const { return std::max(vsapi_->mapNumElements(in_, key), 0); }

    double realAt(const char* key, int index) const { return vsapi_->mapGetFloat(in_, key, index, nullptr); }

    std::optional<std::string> data(const char* key) const {
        int err{};
        const char* v = vsapi_->mapGetData(in_, key, 0, &err);
        if (err)
            return std::nullopt;
        return std::string{v};
    }

private:
    const VSMap* in_{};
    const VSAPI* vsapi_{};
};

struct IntRange {
    int lo{};
    int hi{};
};

// Only an assigned value is validated: like the CPU implementation, a profile default such as ps_num may exceed a small group_size.
int intArg(const ArgReader& args, const char* key, int fallback, IntRange range) {
    const std::optional<int> v = args.integer(key);
    if (!v)
        return fallback;
    if (*v < range.lo || *v > range.hi)
        fail("\""s + key + "\" must be an integer in [" + std::to_string(range.lo) + ", " +
             (range.hi == std::numeric_limits<int>::max() ? "+inf)"s : std::to_string(range.hi) + "]"));
    return *v;
}

Params parseParams(const ArgReader& args, const VSVideoInfo& vi, bool wiener) {
    const std::string profileName = args.data("profile").value_or("fast");
    const std::optional<Profile> profile = parseProfile(profileName);
    if (!profile)
        fail("unrecognized \"profile\", must be \"fast\", \"lc\", \"np\", \"high\" or \"vn\"");

    std::array<double, maxPlanes> sigma{10.0, 10.0, 10.0};
    if (const int m = std::min(args.count("sigma"), maxPlanes); m > 0) {
        for (int i = 0; i < maxPlanes; ++i) {
            sigma[i] = i < m ? args.realAt("sigma", i) : sigma[i - 1];
            if (!std::isfinite(sigma[i]) || sigma[i] < 0.0)
                fail("\"sigma\" must be non-negative finite numbers");
        }
    }

    constexpr int unbounded = std::numeric_limits<int>::max();
    const int radius = intArg(args, "radius", defaultRadius(*profile), {0, maxRadius});
    Params p = profileDefaults(*profile, wiener, radius > 0);
    p.sigma = sigma;
    for (int plane = 0; plane < vi.format.numPlanes; ++plane)
        if (sigma[plane] > 0.0)
            p.activeMask |= 1u << plane;
    p.radius = radius;
    p.blockSize = intArg(args, "block_size", p.blockSize, {1, maxBlockSize});
    if (p.blockSize > vi.width || p.blockSize > vi.height)
        fail("\"block_size\" must not exceed the width or height of the clip");
    p.blockStep = intArg(args, "block_step", std::min(p.blockStep, p.blockSize), {1, p.blockSize});
    p.groupSize = intArg(args, "group_size", p.groupSize, {1, maxGroupSize});
    p.bmRange = intArg(args, "bm_range", p.bmRange, {1, unbounded});
    p.bmStep = intArg(args, "bm_step", p.bmStep, {1, p.bmRange});
    // The predictive search is temporal only: spatial filtering ignores its parameters.
    if (radius > 0) {
        p.psNum = intArg(args, "ps_num", p.psNum, {1, p.groupSize});
        p.psRange = intArg(args, "ps_range", p.psRange, {1, unbounded});
        p.psStep = intArg(args, "ps_step", p.psStep, {1, p.psRange});
    }

    p.thMSE = args.real("th_mse").value_or(defaultThMSE(*profile, wiener, sigma[0]));
    if (p.thMSE < 0.0)
        fail("\"th_mse\" must be a non-negative number");
    // Without block matching every group holds just its reference block, which sizes the kernels and buffers.
    if (p.thMSE == 0.0)
        p.groupSize = 1;
    // Hard thresholding is basic only: final estimates ignore hard_thr.
    if (!wiener) {
        p.lambda = args.real("hard_thr").value_or(p.lambda);
        if (p.lambda <= 0.0)
            fail("\"hard_thr\" must be a positive number");
    }

    if (vi.format.colorFamily == cfRGB) {
        p.matrix = matrixOPP;
    } else {
        p.matrix = args.integer("matrix").value_or(matrixUnspecified);
        if (p.matrix == matrixUnspecified)
            p.matrix = defaultMatrix(vi.width, vi.height);
        else if (!matrixCoefficients(p.matrix))
            fail("unsupported \"matrix\"");
    }
    return p;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Kernel configuration

// The planes a stage filters at one size, with the groups of one block matching: all planes, or of sub-sampled YUV input the luma plane or the chroma planes.
enum class StagePlanes { all, luma, chroma };

struct Plan {
    int width{};
    int height{};
    int planes{};
    std::vector<int> activePlanes;
    bool opp{}; // RGB input, filtered in the opponent color space
    int reduceW{}; // a chroma stage's window plane 0 averages 2^reduceW x 2^reduceH luma samples, which block matching takes
    int reduceH{};
    bool fp16Input{};
    bool fp16Math{};
    bool zScalar{};
    int slots{};
    int blockPadded{};
    bool groupSwizzle{};
    int refCols{};
    int refRows{};
    int batchRows{};
    bool noMatching{};
    float thSSE{};
    std::array<float, maxPlanes * 4> coef{};
    int bmSubgroups{};
    int bmWindows{};
    int bmFullRows{};
    int bmFullCols{1};
    int bmPredictiveRows{1};
    int fullCols{};
    int fullRows{};
    int fullPitch{};
    bool bmSlotKeys{};
    int psCols{1};
    int psRows{1};
    bool psUnion{};
    bool psPair{};
    bool halfSelect{};
    int bmChunk{};
    bool bmSingleChunk{};
    bool bmCorrelation{};
    bool bmRefInRegs{};
    bool fullRowMajor{};
    bool psRowMajor{};
    int filterWorkgroup{};
    bool globalGroup{};
    bool pingpong{};
    int filterGroupsX{};
    int64_t groupBytes{};
    int searchMargin{};
    int tileMargin{};
    int tileRefs{};
    int tileSpan{};
    bool accTile{};
    int64_t normalizeShared{};
    int64_t bmShared{};
    int64_t filterShared{};
};

int64_t storeBytes(const Plan& plan) {
    return plan.fp16Input ? 2 : 4;
}

int64_t planeElements(const Plan& plan) {
    return int64_t{plan.width} * plan.height;
}

// An accumulator slot (ACC_SLOT in shaders.h): the numerator plane, then the denominator plane.
int64_t accSlotBytes(const Plan& plan) {
    return planeElements(plan) * accBytes;
}

int64_t batchRefs(const Plan& plan) {
    return int64_t{plan.batchRows} * plan.refCols;
}

// Filter tiles of the reference blocks in `rows` rows of a batch.
int64_t batchTiles(const Plan& plan, int rows) {
    return int64_t{divCeil(rows, plan.tileRefs)} * divCeil(plan.refCols, plan.tileRefs);
}

// A group member (MATCH_T in shaders.h): packed position, and window frame when filtering temporally.
int64_t matchBytes(const Params& p) {
    return static_cast<int64_t>(sizeof(uint32_t)) * (p.radius > 0 ? 2 : 1);
}

// A window buffer of a plane per ring slot, padded past the last plane: items read up to (ny - 1) * step rows past the bottom edge, and full-search items of
// several columns up to (NX_FULL - 1) * BM_STEP samples past the right edge; only the candidates rejected there take them.
int64_t windowBytes(const Params& p, const Plan& plan) {
    const int64_t rowsPast = std::max((plan.bmFullRows - 1) * p.bmStep, (plan.bmPredictiveRows - 1) * p.psStep);
    return (planeElements(plan) * plan.slots + rowsPast * plan.width + int64_t{plan.bmFullCols - 1} * p.bmStep) * storeBytes(plan);
}

// cos(pi * q / (2n)), q in [0, 4n), for each transform size above the codelets: the block size first, then 33..group size.
std::vector<float> buildCosTable(const Params& p) {
    std::vector<float> table;
    const auto append = [&table](int n) {
        for (int q = 0; q < n * 4; ++q)
            table.push_back(static_cast<float>(std::cos(std::numbers::pi * q / (2.0 * n))));
    };
    if (p.blockSize > dct::maxCodeletSize)
        append(p.blockSize);
    for (int n = dct::maxCodeletSize + 1; n <= p.groupSize; ++n)
        append(n);
    return table;
}

// Search positions along one axis of the largest search window, which the frame may clip.
int windowSide(int range, int step, int extent, int blockSize) {
    return static_cast<int>(std::min(int64_t{range / step} * 2, int64_t{(extent - blockSize) / step})) + 1;
}

// Candidate slots of one search window, rows padded to whole items.
int64_t windowCandidates(int cols, int rows, int itemRows) {
    return int64_t{divCeil(rows, itemRows) * itemRows} * cols;
}

// Rows and columns per item of a search in a single chunk: an item costs the distance operations of its candidates (an FMA per sample in correlation form, else
// a subtraction and an FMA) plus the window rows its lane loads (in correlation form with the mean offset, and an energy FMA per sample of each candidate
// column), and the lanes take items a subgroup at a time. Ties keep fewer columns.
std::pair<int, int> itemShape(int cols, int rows, int windows, int step, int blockSize, int sg, double loadCost, bool correlation, int maxRows, int maxCols) {
    const double sampleCost = correlation ? 1.0 : 2.0;
    const double sampleLoadCost = correlation ? loadCost + 1.0 : loadCost;
    std::pair best{1, 1};
    double bestCost = std::numeric_limits<double>::infinity();
    for (int nx = 1; nx <= std::min(maxCols, cols); ++nx) {
        for (int ny = 1; ny <= std::min(maxRows, rows) && ny * nx <= bmItemCandidatesMax; ++ny) {
            const int64_t items = int64_t{divCeil(rows, ny)} * divCeil(cols, nx) * windows;
            const double rowCost = sampleLoadCost * ((nx - 1) * step + blockSize) + (correlation ? nx * blockSize : 0);
            const double perItem = sampleCost * ny * nx * blockSize * blockSize + rowCost * ((ny - 1) * step + blockSize);
            const double cost = static_cast<double>((items + sg - 1) / sg) * perItem;
            if (cost < bestCost) {
                best = {ny, nx};
                bestCost = cost;
            }
        }
    }
    return best;
}

// The largest half precision value not above v >= 0: a half precision value exceeds it exactly when it exceeds v.
float halfBelow(float v) {
    constexpr float halfMax = 65504.0f;
    if (v >= halfMax)
        return halfMax;
    // Normal halves of exponent e step by 2^(e - 10), subnormal ones by 2^-24; ilogb, which raises FE_INVALID for 0, sees only the former.
    const float step = v < 0x1p-14f ? 0x1p-24f : std::ldexp(1.0f, std::ilogb(v) - 10);
    return std::floor(v / step) * step;
}

// The plan of the stage filtering `planes` of vi, p.activeMask holding the planes it filters. A chroma stage's windows hold the luma plane reduced to the
// chroma planes' size as plane 0, besides the chroma planes.
Plan makePlan(const Params& p, const VSVideoInfo& vi, StagePlanes planes, const Gpu& gpu) {
    const bool fp16Input = vi.format.bitsPerSample == 16;
    const int reduceW = planes == StagePlanes::chroma ? vi.format.subSamplingW : 0;
    const int reduceH = planes == StagePlanes::chroma ? vi.format.subSamplingH : 0;
    Plan plan{.width = vi.width >> reduceW, .height = vi.height >> reduceH, .planes = planes == StagePlanes::luma ? 1 : vi.format.numPlanes,
              .opp = vi.format.colorFamily == cfRGB, .reduceW = reduceW, .reduceH = reduceH, .fp16Input = fp16Input,
              .fp16Math = gpu.fp16Math && fp16Input, .slots = std::min(p.radius * 2 + 1, vi.numFrames)};
    if (p.blockSize > plan.width || p.blockSize > plan.height)
        fail("\"block_size\" must not exceed the width or height of the chroma planes, as they are filtered");
    // Single precision groups run the codelet z-pass on single lines (Z_SCALAR in shaders.h), which halves the registers a line pair takes.
    plan.zScalar = !plan.fp16Math;

    plan.refCols = divCeil(plan.width - p.blockSize, p.blockStep) + 1;
    plan.refRows = divCeil(plan.height - p.blockSize, p.blockStep) + 1;

    // Mirrors the shared arrays of the normalize kernel.
    const int64_t normalizeSpan = imageTile + p.blockSize - 1;
    plan.normalizeShared = (normalizeSpan + imageTile) * normalizeSpan * static_cast<int64_t>(sizeof(float));
    if (plan.normalizeShared > gpu.maxSharedMemory)
        fail("\"block_size\" is too large for the device's shared memory");

    const std::array<double, maxPlanes> norms = matrixNorms(p.matrix);
    const double thMSE = p.thMSE * norms[0];
    plan.noMatching = p.groupSize == 1 || thMSE <= 0.0;
    plan.thSSE = static_cast<float>(thMSE * p.blockSize * p.blockSize / (255.0 * 255.0));

    // Coefficients are in the domain prescaled by the inverse square root of the transform gain, where the gain cancels.
    const std::array<double, 4> thresholdFactors{1.0, std::numbers::sqrt2, 2.0, std::sqrt(8.0)};
    for (int plane = 0; plane < plan.planes; ++plane) {
        if ((p.activeMask >> plane & 1) != 0)
            plan.activePlanes.push_back(plane);
        const double sigma = p.sigma[plane] / 255.0 * norms[plane];
        for (int flag = 0; flag < 4; ++flag)
            plan.coef[plane * 4 + flag] = static_cast<float>(p.wiener ? std::max(sigma * sigma * (1 << flag), double{std::numeric_limits<float>::min()})
                                                                     : sigma * p.lambda * thresholdFactors[flag]);
    }
    // Half precision spectra are thresholded in half precision, at the same decisions.
    if (plan.fp16Math && !p.wiener)
        std::ranges::transform(plan.coef, plan.coef.begin(), halfBelow);

    // Mirrors the shared arrays of the blockMatch kernel.
    const auto sg = static_cast<int>(gpu.subgroupSize);
    // Candidates a block or more apart share no window rows, so their items hold a single row.
    plan.bmFullRows = p.bmStep < p.blockSize ? bmItemRows : 1;
    plan.fullCols = windowSide(p.bmRange, p.bmStep, plan.width, p.blockSize);
    plan.fullRows = windowSide(p.bmRange, p.bmStep, plan.height, p.blockSize);
    // The predictive search is temporal only: spatial plans keep its placeholder layout of a single candidate, which no spatial kernel takes.
    if (p.radius > 0) {
        plan.bmPredictiveRows = p.psStep >= p.blockSize ? 1 : p.groupSize > bmSmallGroup ? bmPredictiveItemRows : bmItemRows;
        plan.psCols = windowSide(p.psRange, p.psStep, plan.width, p.blockSize);
        plan.psRows = windowSide(p.psRange, p.psStep, plan.height, p.blockSize);
    }
    // Row-major slots of a lane lie lanes apart (SG, or SG / 2 for a half-lane): lanes / pitch rows down and lanes % pitch columns across, or a row further and
    // pitch - lanes % pitch columns back, the nearer at the squared distance laneSpacing. Diagonal neighbours there would have correlated distances (see
    // blockMatch).
    const auto laneSpacing = [](int64_t pitch, int64_t lanes) {
        const int64_t down = lanes / pitch;
        const int64_t across = lanes % pitch;
        return std::min(down * down + across * across, (down + 1) * (down + 1) + (pitch - across) * (pitch - across));
    };
    // A spatial search wider than a subgroup is keyed by slot (see selectSlots), its rows padded until a lane's slots lie apart; narrower ones, with few
    // candidates, run faster on the general merge (measured). No pitch puts a lane's slots further apart than SG columns in a row.
    plan.bmSlotKeys = !plan.noMatching && p.radius == 0 && plan.fullCols > sg;
    plan.fullPitch = plan.fullCols;
    while (plan.bmSlotKeys && laneSpacing(plan.fullPitch, sg) < std::min(bmSpatialLaneSpacing, sg * sg))
        ++plan.fullPitch;
    // A single chunk holds the candidates of every search without item padding, and stages the merges of the rest set in its first 4 * GROUP words; shared
    // memory bounds how many workgroups an SM runs, so every word counts.
    const int64_t list = int64_t{p.groupSize} * static_cast<int64_t>(sizeof(uint32_t));
    const auto exactCandidatesOf = [&](int psCols, int psRows) {
        return std::max(int64_t{plan.fullPitch} * plan.fullRows,
                        p.radius > 0 ? std::max(int64_t{psCols} * psRows * p.psNum, int64_t{p.groupSize} * 4) : int64_t{0});
    };
    // The search centers of a frame mostly lie a step or so apart, their windows nearly the same: where their bounding box fits a window one step larger, it is
    // searched as a single window, unless the larger layout takes more slots.
    if (p.radius > 0) {
        const int unionCols = std::min(plan.psCols + 1, (plan.width - p.blockSize) / p.psStep + 1);
        const int unionRows = std::min(plan.psRows + 1, (plan.height - p.blockSize) / p.psStep + 1);
        plan.psUnion = p.psNum > 1 && exactCandidatesOf(unionCols, unionRows) <= exactCandidatesOf(plan.psCols, plan.psRows);
        if (plan.psUnion) {
            plan.psCols = unionCols;
            plan.psRows = unionRows;
        }
    }
    plan.bmWindows = p.radius > 0 ? p.psNum + (plan.psUnion ? 1 : 0) : 1;
    const int64_t fullCandidates = windowCandidates(plan.fullCols, plan.fullRows, plan.bmFullRows);
    const int64_t maxCandidates = p.radius == 0 ? fullCandidates
                                                : std::max(fullCandidates, windowCandidates(plan.psCols, plan.psRows, plan.bmPredictiveRows) * p.psNum);
    if (!plan.noMatching && !std::in_range<int32_t>(maxCandidates))
        fail("too many search candidates, decrease \"bm_range\", \"ps_range\" or \"ps_num\"");
    int64_t exactCandidates = exactCandidatesOf(plan.psCols, plan.psRows);
    // Spatial windows no wider than a subgroup are register bound: a reference in shared memory frees the registers their selection network needs (measured).
    // Only NVIDIA's compiler keeps the block, indexed by row at run time, in registers; RADV indexes it through branch ladders and AMD's Windows compiler
    // through scratch memory, both far slower than shared memory (RX 7900 XTX on RADV, BM3D(radius=2): blockMatch 4.9 -> 2.9 ms).
    plan.bmRefInRegs = gpu.nvidiaDriver && p.blockSize <= bmRefInRegsMax && (p.radius > 0 || plan.fullCols > sg);
    // Without matching (NO_MATCHING) the kernel declares no search arrays. The limit includes padding, and a driver laying the arrays out in another order may
    // pad each vec4 one (the search windows and a shared reference block) by up to 12 bytes.
    const auto bmShared = [&](int windows, int subgroups, int64_t chunk, bool singleChunk) {
        if (plan.noMatching)
            return int64_t{0};
        const int64_t perSubgroup = (plan.bmRefInRegs ? 0 : int64_t{p.blockSize} * divCeil(p.blockSize, 4) * 4 * static_cast<int64_t>(sizeof(float))) +
                                    int64_t{windows} * 4 * static_cast<int64_t>(sizeof(uint32_t)) + chunk * static_cast<int64_t>(sizeof(uint32_t)) +
                                    list * (plan.bmSlotKeys && singleChunk ? 1 : 2) + (singleChunk ? 0 : list * (p.radius > 0 ? 4 : 2)) +
                                    (p.radius > 0 ? list * 4 + int64_t{p.psNum} * 2 * static_cast<int64_t>(sizeof(uint32_t)) : 0);
        return perSubgroup * subgroups + (plan.bmRefInRegs ? 1 : 2) * 12;
    };
    plan.psRowMajor = laneSpacing(plan.psCols, sg) > 2;
    // Distances in correlation form take the reference block offset by its mean, which pays off for blocks from bmCorrelationMinBlock on, read from shared
    // memory. Smaller blocks keep plain differences wherever their reference lives: one in registers, which the compiler reads again from the window instead,
    // loses with it (measured). The distance of a duplicate block is then a rounding residual, of up to 2 * FLT_EPSILON * n * (n + BLOCK) for n samples in [0,
    // 1], rather than 0: smaller thresholds keep plain differences, which match duplicates as the CPU implementation does.
    const auto blockArea = static_cast<double>(p.blockSize) * p.blockSize;
    plan.bmCorrelation =
        p.blockSize >= bmCorrelationMinBlock && plan.thSSE >= 2.0 * std::numeric_limits<float>::epsilon() * blockArea * (blockArea + p.blockSize);
    // llvmpipe runs the subgroups of a workgroup as coroutines that every barrier suspends, subgroup ones too, and ends the workgroup once one of them returns:
    // a subgroup whose search takes more subgroup barriers than another one's would stop halfway.
    plan.bmSubgroups = gpu.llvmpipeDriver ? 1 : std::min(bmSubgroupsPreferred, gpu.maxWorkgroup / sg);
    plan.bmSingleChunk = exactCandidates <= bmChunkMax && bmShared(plan.bmWindows, 1, exactCandidates, true) <= gpu.maxSharedMemory;
    // Slot keys need a single chunk: where only the padding keeps the search from fitting one, the general merge takes it unpadded.
    if (!plan.bmSingleChunk && plan.fullPitch > plan.fullCols) {
        plan.bmSlotKeys = false;
        plan.fullPitch = plan.fullCols;
        exactCandidates = exactCandidatesOf(plan.psCols, plan.psRows);
        plan.bmSingleChunk = exactCandidates <= bmChunkMax && bmShared(plan.bmWindows, 1, exactCandidates, true) <= gpu.maxSharedMemory;
    }
    // A search in several chunks takes the general merge.
    plan.bmSlotKeys = plan.bmSlotKeys && plan.bmSingleChunk;
    plan.fullRowMajor = plan.bmSlotKeys || laneSpacing(plan.fullPitch, sg) > 2;
    if (plan.bmSingleChunk) {
        plan.bmChunk = static_cast<int>(exactCandidates);
        while (bmShared(plan.bmWindows, plan.bmSubgroups, plan.bmChunk, true) > gpu.maxSharedMemory)
            --plan.bmSubgroups;
        // The backward and forward predictive searches of a frame distance run in one pass where the chunk holds both, unless the records of the second side
        // cost an SM a workgroup or the workgroup a subgroup. The rest set merge of the first side stages in the chunk's first 4 * GROUP words, which must not
        // reach the second side's.
        if (p.radius > 0 && !plan.noMatching) {
            const int64_t psSlots = int64_t{plan.psCols} * plan.psRows;
            const int sideWindows = plan.psUnion ? 1 : p.psNum;
            const int64_t shared = bmShared(plan.bmWindows, plan.bmSubgroups, plan.bmChunk, true);
            const int64_t pairShared = bmShared(plan.bmWindows * 2, plan.bmSubgroups, plan.bmChunk, true);
            plan.psPair = psSlots >= int64_t{p.groupSize} * 4 && 2 * sideWindows * psSlots <= exactCandidates && pairShared <= gpu.maxSharedMemory &&
                          gpu.maxSharedMemory / pairShared >= gpu.maxSharedMemory / shared;
            if (plan.psPair)
                plan.bmWindows *= 2;
            // The two sides select at once in the halves of a 32-lane subgroup (see selectSides), the forward side's list after the candidates, where one
            // window per side leaves room for it. Plans of smaller chunks lose by it: their kernels get too few registers for it and spill (measured).
            plan.halfSelect = plan.psPair && sg == 32 && gpu.clusteredOps && plan.bmChunk >= std::max(p.groupSize * 6, bmHalfSelectMinChunk) &&
                              2 * psSlots <= plan.bmChunk - 2 * p.groupSize;
            // selectSides takes the slots of a half-lane SG / 2 apart.
            plan.psRowMajor = plan.psRowMajor && (!plan.halfSelect || laneSpacing(plan.psCols, sg / 2) > 2);
        }
        std::tie(plan.bmFullRows, plan.bmFullCols) =
            itemShape(plan.fullCols, plan.fullRows, 1, p.bmStep, p.blockSize, sg, bmFullLoadCost, plan.bmCorrelation, bmItemRowsMax, bmItemColsMax);
        // Most union windows are a single window, which items of more rows fill in one pass of the subgroup. Items of SG / 4 rows or more in item order would
        // put the slots of a half-lane at most two columns apart, whose correlated distances slow the selection of groups larger than bmSmallGroup by more than
        // the items save (measured).
        const int psRowsMax = plan.halfSelect && !plan.psRowMajor && p.groupSize > bmSmallGroup ? std::min(bmPredictiveItemRowsMax, sg / 4 - 1)
                                                                                                    : bmPredictiveItemRowsMax;
        if (p.radius > 0)
            plan.bmPredictiveRows = itemShape(plan.psCols, plan.psRows, (plan.psUnion ? 1 : p.psNum) * (plan.psPair ? 2 : 1), p.psStep, p.blockSize, sg,
                                              bmPredictiveLoadCost, plan.bmCorrelation, psRowsMax, 1).first;
    } else {
        // Chunks hold whole items of either search.
        static_assert(bmItemRows % bmPredictiveItemRows == 0 && bmChunkMax % bmItemRows == 0);
        plan.bmChunk = divCeil(static_cast<int>(std::min<int64_t>(maxCandidates, bmChunkMax)), bmItemRows) * bmItemRows;
        while (bmShared(plan.bmWindows, plan.bmSubgroups, plan.bmChunk, false) > gpu.maxSharedMemory) {
            if (plan.bmSubgroups > 1)
                --plan.bmSubgroups;
            else if (plan.bmChunk > bmItemRows)
                plan.bmChunk = std::max(plan.bmChunk / 2 / bmItemRows * bmItemRows, bmItemRows);
            else
                fail("block matching does not fit into the device's shared memory, decrease \"group_size\", \"ps_num\" or \"block_size\"");
        }
    }
    plan.bmShared = bmShared(plan.bmWindows, plan.bmSubgroups, plan.bmChunk, plan.bmSingleChunk);

    // Mirrors the shared arrays of the filter kernel. A block row holds 2 * halfBlock elements; for 8-byte elements an odd stride puts the rows a pass reads at
    // once into distinct banks, while 4-byte elements fare better with rows aligned for 16-byte loads (measured).
    const int halfBlock = (p.blockSize + 1) / 2;
    plan.filterWorkgroup = std::min(std::clamp(static_cast<int>(std::bit_ceil(static_cast<unsigned>(p.groupSize * halfBlock))),
                                               std::max(filterWorkgroupMin, sg), std::max(filterWorkgroupMax, sg)), gpu.maxWorkgroup);
    plan.pingpong = p.blockSize > dct::maxCodeletSize || p.groupSize > dct::maxCodeletSize;
    const int elementBytes = plan.fp16Math ? 4 : 8;
    plan.blockPadded = 2 * halfBlock + (elementBytes == 8 ? 1 : 0);
    plan.groupBytes = int64_t{p.groupSize} * halfBlock * plan.blockPadded * elementBytes * (p.wiener ? 2 : 1) * (plan.pingpong ? 2 : 1);
    // Wiener groups with a codelet z-pass keep the subgroup sums of the shrinkage in their own data unless the group is in memory (see STAT_IN_REF).
    const int64_t partialShared = std::max(filterWorkgroupLimit / sg, 1) * static_cast<int64_t>(sizeof(float));
    const int64_t filterFixedShared = p.wiener && p.groupSize <= dct::maxCodeletSize ? 0 : partialShared;
    plan.globalGroup = plan.groupBytes + filterFixedShared > gpu.maxSharedMemory;
    const int64_t groupShared = plan.globalGroup ? partialShared : plan.groupBytes + filterFixedShared;

    // Tiles of filterTileRefs x filterTileRefs reference blocks share an accumulation tile covering their search windows. It pays off only when far more
    // estimates land in the tile than its flush writes back, and not when it leaves an SM few workgroups where more would run without it. Basic groups of half
    // precision, which take half the shared memory and keep their registers next to a tile, already gain from half as many estimates (measured).
    plan.searchMargin = std::min(p.bmRange / p.bmStep * p.bmStep, std::max(plan.width, plan.height));
    const auto tileSpanOf = [&](int margin) { return (filterTileRefs - 1) * p.blockStep + p.blockSize + margin * 2; };
    const auto tileBytesOf = [&](int margin) { return int64_t{tileSpanOf(margin)} * tileSpanOf(margin) * static_cast<int64_t>(sizeof(float)); };
    const int span = tileSpanOf(plan.searchMargin);
    const double tileSamples = static_cast<double>(p.groupSize) * p.blockSize * p.blockSize * filterTileRefs * filterTileRefs;
    const int64_t tileShared = tileBytesOf(plan.searchMargin);
    const int64_t tileWorkgroups = gpu.maxSharedMemory / (groupShared + tileShared);
    const double tileGain = !p.wiener && elementBytes == 4 ? filterTileGain / 2 : filterTileGain;
    plan.accTile = tileWorkgroups > 0 && tileSamples >= tileGain * span * span &&
                   (tileWorkgroups >= (p.wiener ? filterTileWorkgroups : filterTileWorkgroupsBasic) || tileWorkgroups == gpu.maxSharedMemory / groupShared);
    // Without it, a spatial workgroup still takes small tiles, whose neighbouring groups share most samples in its SM's L1; temporal groups do not gain by it.
    plan.tileRefs = plan.accTile ? filterTileRefs : p.radius == 0 ? filterSpatialTileRefs : 1;
    // The basic tile of half precision groups narrows its margin, down to 3/4 of the search's, where that fits another workgroup into an SM: the farthest
    // matches of its outer reference blocks then go to memory. Single precision groups lose by it, the narrower tile costing them registers (measured).
    plan.tileMargin = plan.searchMargin;
    if (plan.accTile && !p.wiener && elementBytes == 4)
        for (int m = plan.searchMargin - 1; m * 4 >= plan.searchMargin * 3; --m)
            if (gpu.maxSharedMemory / (groupShared + tileBytesOf(m)) > tileWorkgroups) {
                plan.tileMargin = m;
                break;
            }
    plan.tileSpan = plan.accTile ? tileSpanOf(plan.tileMargin) : 1;

    // Without the odd stride, blocks of four row pairs of 8-byte elements are permuted to stay free of bank conflicts (see swizzled in shaders.h), where that
    // fits more workgroups into an SM. The tile stays the one chosen for the padded layout, and so does the workgroup size for groups of up to
    // filterPaddedSizedGroup blocks. Larger ones size it for the permuted layout: their single precision z-lines need more registers than NVIDIA leaves the
    // padded layout's larger workgroups (measured).
    const int64_t workgroupShared = groupShared + (plan.accTile ? tileBytesOf(plan.tileMargin) : 0);
    const int64_t paddingBytes = plan.groupBytes / plan.blockPadded;
    if (elementBytes == 8 && halfBlock == 4 && !plan.pingpong && !plan.globalGroup &&
        gpu.maxSharedMemory / (workgroupShared - paddingBytes) > gpu.maxSharedMemory / workgroupShared) {
        plan.groupSwizzle = true;
        --plan.blockPadded;
        plan.groupBytes -= paddingBytes;
    }
    plan.filterShared = workgroupShared - (plan.groupSwizzle ? paddingBytes : 0);

    // Where shared memory leaves few workgroups per SM, larger workgroups keep more warps busy. The count is modeled against the device's limit per workgroup,
    // as filterWarpsTarget was measured with, though NVIDIA's real carveout is about twice that.
    const int64_t workgroupsPerSm = std::max<int64_t>(gpu.maxSharedMemory / (p.groupSize > filterPaddedSizedGroup ? plan.filterShared : workgroupShared), 1);
    while (plan.filterWorkgroup < std::min(filterWorkgroupLimit, gpu.maxWorkgroup) && workgroupsPerSm * plan.filterWorkgroup / sg < filterWarpsTarget)
        plan.filterWorkgroup *= 2;
    // Single precision basic groups of filterTemporalWideGroup blocks or more, gathered from several frames without a tile, take twice the invocations, which
    // keep more of their loads in flight (measured).
    if (p.radius > 0 && !p.wiener && elementBytes == 8 && !plan.accTile && p.groupSize >= filterTemporalWideGroup)
        plan.filterWorkgroup = std::min(plan.filterWorkgroup * 2, std::min(filterWorkgroupLimit, gpu.maxWorkgroup));

    // Matching and filtering run in batches of whole tile rows of reference blocks, bounded by the size of the matches, or of fewer rows where the bound leaves
    // no whole tile row.
    const int64_t rowsBudget = std::min(matchBudget, gpu.maxStorageRange) / (int64_t{plan.refCols} * p.groupSize * matchBytes(p));
    const int64_t wholeRows = rowsBudget / plan.tileRefs * plan.tileRefs;
    plan.batchRows = static_cast<int>(std::min<int64_t>(wholeRows > 0 ? wholeRows : std::max<int64_t>(rowsBudget, 1), plan.refRows));
    plan.filterGroupsX = static_cast<int>(std::min<int64_t>(batchTiles(plan, plan.batchRows), gpu.maxGroupCountX));
    if (plan.globalGroup) {
        const int64_t budget = std::min(globalGroupBudget, gpu.maxStorageRange);
        plan.filterGroupsX = std::clamp(static_cast<int>(budget / (plan.groupBytes * plan.planes)), 1, plan.filterGroupsX);
    }
    return plan;
}

std::string floatBits(float v) {
    return "uintBitsToFloat(" + std::to_string(std::bit_cast<uint32_t>(v)) + "u)";
}

std::string buildPreamble(const Params& p, const Plan& plan, const Gpu& gpu) {
    const bool fp16Math = plan.fp16Math;
    std::string s = "#version 460\n"
                    "#extension GL_EXT_shader_16bit_storage : require\n"
                    "#extension GL_KHR_shader_subgroup_basic : require\n"
                    "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
                    "#extension GL_KHR_shader_subgroup_ballot : require\n"
                    "#extension GL_KHR_shader_subgroup_shuffle : require\n"
                    "#extension GL_EXT_control_flow_attributes : require\n";
    if (fp16Math)
        s += "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";
    if (gpu.floatAtomics)
        s += "#extension GL_EXT_shader_atomic_float : require\n";
    if (plan.halfSelect)
        s += "#extension GL_KHR_shader_subgroup_clustered : require\n";

    std::string coef;
    for (int i = 0; i < plan.planes * 4; ++i)
        coef += (i ? ", " : "") + floatBits(plan.coef[i]);
    // Per group size: the prescale of the transform gain n and the weight factor 1 / (scale * n) as the sum of two floats, rounded here because the device's
    // inversesqrt and division would bias all estimates of a group size by the same factor. Bit patterns keep the table a constant expression.
    const auto bits = [](float v) { return std::to_string(std::bit_cast<uint32_t>(v)) + "u"; };
    std::string gain;
    for (int k = 1; k <= p.groupSize; ++k) {
        const double n = 8.0 * k * p.blockSize * p.blockSize;
        const auto scale = static_cast<float>(1.0 / std::sqrt(n));
        const double weight = 1.0 / (scale * n);
        const auto hi = static_cast<float>(weight);
        gain += (k > 1 ? ", " : "") + bits(scale) + ", " + bits(hi) + ", " + bits(static_cast<float>(weight - hi));
    }
    std::string activePlanes;
    for (const int plane : plan.activePlanes)
        activePlanes += (activePlanes.empty() ? "" : ", ") + std::to_string(plane);

    const std::vector<std::pair<std::string_view, std::string>> defines{
        {"WIDTH", std::to_string(plan.width)},
        {"HEIGHT", std::to_string(plan.height)},
        {"PLANES", std::to_string(plan.planes)},
        {"ACC_PLANES", std::to_string(accPlanes)},
        {"ACTIVE_PLANES", activePlanes},
        {"ACTIVE_MASK", std::to_string(p.activeMask)},
        {"OPP", plan.opp ? "1" : "0"},
        {"REDUCE_W", std::to_string(plan.reduceW)},
        {"REDUCE_H", std::to_string(plan.reduceH)},
        {"STORE_T", plan.fp16Input ? "float16_t" : "float"},
        {"T", fp16Math ? "f16vec2" : "vec2"},
        {"S", fp16Math ? "float16_t" : "float"},
        {"FLOAT_ATOMICS", gpu.floatAtomics ? "1" : "0"},
        {"IMAGE_TILE", std::to_string(imageTile)},
        {"SLOTS", std::to_string(plan.slots)},
        {"RADIUS", std::to_string(p.radius)},
        {"BLOCK", std::to_string(p.blockSize)},
        {"BLOCK_P", std::to_string(plan.blockPadded)},
        {"GROUP_SWIZZLE", plan.groupSwizzle ? "1" : "0"},
        {"BLOCK_STEP", std::to_string(p.blockStep)},
        {"GROUP", std::to_string(p.groupSize)},
        {"BM_RANGE", std::to_string(p.bmRange)},
        {"BM_STEP", std::to_string(p.bmStep)},
        {"PS_NUM", std::to_string(p.psNum)},
        {"PS_RANGE", std::to_string(p.psRange)},
        {"PS_STEP", std::to_string(p.psStep)},
        {"REF_COLS", std::to_string(plan.refCols)},
        {"TH_SSE", floatBits(plan.thSSE)},
        {"NO_MATCHING", plan.noMatching ? "1" : "0"},
        {"WIENER", p.wiener ? "1" : "0"},
        {"SG", std::to_string(gpu.subgroupSize)},
        {"NSG", std::to_string(plan.bmSubgroups)},
        {"MAX_WINDOWS", std::to_string(plan.bmWindows)},
        {"NY_FULL", std::to_string(plan.bmFullRows)},
        {"NX_FULL", std::to_string(plan.bmFullCols)},
        {"NY_PS", std::to_string(plan.bmPredictiveRows)},
        {"FULL_COLS", std::to_string(plan.fullCols)},
        {"FULL_ROWS", std::to_string(plan.fullRows)},
        {"FULL_PITCH", std::to_string(plan.fullPitch)},
        {"SLOT_KEYS", plan.bmSlotKeys ? "1" : "0"},
        {"PS_COLS", std::to_string(plan.psCols)},
        {"PS_ROWS", std::to_string(plan.psRows)},
        {"PS_UNION", plan.psUnion ? "1" : "0"},
        {"PS_PAIR", plan.psPair ? "1" : "0"},
        {"HALF_SELECT", plan.halfSelect ? "1" : "0"},
        {"REF_IN_REGS", plan.bmRefInRegs ? "1" : "0"},
        {"WHOLE_ROW_LOADS", gpu.nvidiaDriver ? "0" : "1"},
        {"SSD_CORRELATION", plan.bmCorrelation ? "1" : "0"},
        {"CHUNK", std::to_string(plan.bmChunk)},
        {"SINGLE_CHUNK", plan.bmSingleChunk ? "1" : "0"},
        {"FULL_ROW_MAJOR", plan.fullRowMajor ? "1" : "0"},
        {"PS_ROW_MAJOR", plan.psRowMajor ? "1" : "0"},
        {"WIN_MASK", std::to_string(std::bit_ceil(static_cast<uint64_t>(windowBytes(p, plan) / storeBytes(plan))) - 1) + "u"},
        {"WG", std::to_string(plan.filterWorkgroup)},
        {"GLOBAL_GROUP", plan.globalGroup ? "1" : "0"},
        {"ACC_TILE", plan.accTile ? "1" : "0"},
        {"TILE_REFS", std::to_string(plan.tileRefs)},
        {"TILE_SPAN", std::to_string(plan.tileSpan)},
        {"SEARCH_MARGIN", std::to_string(plan.searchMargin)},
        {"TILE_MARGIN", std::to_string(plan.tileMargin)},
        {"PINGPONG", plan.pingpong ? "1" : "0"},
        // The group size tables follow the block size table (see buildCosTable).
        {"Z_TABLE_BASE", std::to_string(p.blockSize > dct::maxCodeletSize ? p.blockSize * 4 : 0)},
        {"MAX_CODELET", std::to_string(dct::maxCodeletSize)},
        {"COEF_TABLE", coef},
        {"GAIN_TABLE", gain},
        {"FLT_EPSILON", floatBits(std::numeric_limits<float>::epsilon())},
        {"FLT_MAX", floatBits(std::numeric_limits<float>::max())},
        {"DCT2_BLOCK", "dct2_" + std::to_string(p.blockSize)},
        {"DCT3_BLOCK", "dct3_" + std::to_string(p.blockSize)},
        {"FMA(a, b, c)", "fma(T(a), b, c)"},
        {"FMS(a, b, c)", "fma(T(a), b, -(c))"},
        {"FNMS(a, b, c)", "fma(-T(a), b, c)"},
        {"SFMA(a, b, c)", "fma(S(a), b, c)"},
        {"SFMS(a, b, c)", "fma(S(a), b, -(c))"},
        {"SFNMS(a, b, c)", "fma(-S(a), b, c)"},
        // glslang rounds float16_t constants toward zero: half precision codelets take their constants rounded to nearest.
        {"KP(f, h)", fp16Math ? "h" : "f"},
        {"Z_SCALAR", plan.zScalar ? "1" : "0"},
    };
    for (const auto& [name, value] : defines)
        s += "#define "s.append(name) + " " + value + "\n";
    return s;
}

// A codelet, or code calling codelets, on S instead of T: the type T as a whole word becomes S, and the names and FMA macros get scalar spellings.
std::string scalarCodelet(std::string_view codelet) {
    std::string s;
    const auto identifier = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
    for (size_t i = 0; i < codelet.size(); ++i) {
        const bool word = codelet[i] == 'T' && (i == 0 || !identifier(codelet[i - 1])) && (i + 1 == codelet.size() || !identifier(codelet[i + 1]));
        s += word ? 'S' : codelet[i];
    }
    for (const auto& [from, to] :
         {std::pair{"dct2_"sv, "dct2s_"sv}, {"dct3_"sv, "dct3s_"sv}, {"FMA("sv, "SFMA("sv}, {"FMS("sv, "SFMS("sv}, {"FNMS("sv, "SFNMS("sv}})
        s = replaceAll(std::move(s), from, to);
    return s;
}

// The z-pass of one line pair (T) or one line (S, Z_SCALAR) for every group size with a codelet: forward transform, shrinkage, inverse transform. The Wiener
// weights are derived from the reference spectrum first and stored in its place, so only one spectrum is live at a time.
std::string zLineFunction(int groupSize, bool scalar) {
    constexpr std::string_view caseTemplate = R"glsl(
    case @: {
        T a[@], o[@];
#if WIENER
        [[unroll]] for (uint z = 0; z < @; ++z)
            a[z] = G(REF_GRP + swizzled(z, off) + z * BLK_T)[C];
        dct2_@(a, o);
        [[unroll]] for (uint z = 0; z < @; ++z)
            G(REF_GRP + swizzled(z, off) + z * BLK_T)[C] = wienerWeight(o[z], z, row, x, stat);
#endif
        [[unroll]] for (uint z = 0; z < @; ++z)
            a[z] = G(swizzled(z, off) + z * BLK_T)[C];
        dct2_@(a, o);
        [[unroll]] for (uint z = 0; z < @; ++z)
#if WIENER
            o[z] *= G(REF_GRP + swizzled(z, off) + z * BLK_T)[C];
#else
            o[z] = threshold(o[z], z, row, x, stat);
#endif
        dct3_@(o, a);
        [[unroll]] for (uint z = 0; z < @; ++z)
            G(swizzled(z, off) + z * BLK_T)[C] = a[z];
        break;
    }
)glsl";
    std::string s = "void zLine(uint k, uint off, uint row, uint x, inout float stat) {\n    switch (k) {\n";
    for (int n = 1; n <= std::min(groupSize, dct::maxCodeletSize); ++n)
        s += replaceAll(std::string{caseTemplate}, "@", std::to_string(n));
    s += "    default:\n        break;\n    }\n}\n";
    s = replaceAll(std::move(s), "[C]", scalar ? "[row % 2]" : "");
    return scalar ? scalarCodelet(s) : s;
}

std::string filterSource(const Params& p, const std::string& preamble, bool scalarZ, bool globalGroup) {
    std::string s = preamble;
    // A group in memory is coherent within its workgroup only (see Scratch in shaders.h), which takes the Vulkan memory model the core requires.
    if (globalGroup)
        s.insert(s.find('\n') + 1, "#extension GL_KHR_memory_scope_semantics : require\n#pragma use_vulkan_memory_model\n");
    s += shader::common;
    const int maxCodelet = std::min(p.groupSize, dct::maxCodeletSize);
    for (int n = 1; n <= std::max(maxCodelet, p.blockSize <= dct::maxCodeletSize ? p.blockSize : 0); ++n) {
        if (n == p.blockSize || (n <= maxCodelet && !scalarZ)) {
            s += dct::forwardCodelets[n];
            s += dct::inverseCodelets[n];
        }
        if (n <= maxCodelet && scalarZ) {
            s += scalarCodelet(dct::forwardCodelets[n]);
            s += scalarCodelet(dct::inverseCodelets[n]);
        }
    }
    s += shader::filterHead;
    s += zLineFunction(p.groupSize, scalarZ);
    s += shader::filterTail;
    return s;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Pipelines

// Push constant blocks, laid out as declared by the kernels in shaders.h.
struct ConvertPush {
    uint32_t srcStride{};
    uint32_t lumaStride{};
    uint32_t frame{};
    uint32_t planes{};
};

struct BlockMatchPush {
    uint32_t firstFrame{};
    uint32_t numFrames{};
    uint32_t cur{};
    uint32_t refBase{};
    uint32_t refCount{};
};

struct FilterPush {
    uint32_t firstFrame{};
    uint32_t activeLo{};
    uint32_t cur{};
    uint32_t refRow0{};
    uint32_t refRows{};
};

struct NormalizePush {
    uint32_t dstStride{};
    uint32_t frame{};
};

template <typename T>
concept PushConstants = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T> && sizeof(T) <= 128;

static_assert(PushConstants<ConvertPush> && sizeof(ConvertPush) == 16);
static_assert(PushConstants<BlockMatchPush> && sizeof(BlockMatchPush) == 20);
static_assert(PushConstants<FilterPush> && sizeof(FilterPush) == 20);
static_assert(PushConstants<NormalizePush> && sizeof(NormalizePush) == 8);

struct BindingLayout {
    uint32_t binding{};
    uint32_t count{};
};

struct Kernel {
    SetLayoutOwner setLayout;
    PipelineLayoutOwner pipelineLayout;
    PipelineOwner pipeline;
    const char* name{};
    std::string statistics; // as the driver reports them, when profiling
};

// A float controls execution mode for one width, with the capability it requires.
struct FloatMode {
    uint32_t mode{};
    uint32_t capability{};
    uint32_t width{};
};

constexpr uint32_t modeDenormPreserve = 4459;
constexpr uint32_t modeSignedZeroInfNanPreserve = 4461;
constexpr uint32_t modeRoundingModeRTE = 4462;
constexpr uint32_t capabilityDenormPreserve = 4464;
constexpr uint32_t capabilitySignedZeroInfNanPreserve = 4466;
constexpr uint32_t capabilityRoundingModeRTE = 4467;

struct KernelSpec {
    const char* name{};
    std::string source;
    std::span<const BindingLayout> layout;
    uint32_t pushSize{};
    bool pinSubgroup{};
    std::span<const FloatMode> floatModes;
    int64_t sharedBytes{}; // as makePlan sizes the kernel's shared arrays
};

// The words of a SPIR-V module with `modes` added (and their capabilities): glslang keeps a single spirv_execution_mode of a mode, where a driver tying the
// 16-bit denorm mode to other widths needs one for each.
std::vector<uint32_t> withFloatModes(std::span<const uint32_t> code, std::span<const FloatMode> modes) {
    constexpr size_t headerWords = 5;
    constexpr uint32_t opEntryPoint = 15;
    constexpr uint32_t opExecutionMode = 16;
    constexpr uint32_t opCapability = 17;
    constexpr uint32_t opExecutionModeId = 331;
    std::vector<uint32_t> words(code.begin(), code.begin() + headerWords);
    uint32_t entry{};
    bool capabilitiesAdded = false;
    bool modesAdded = false;
    for (size_t i = headerWords; i < code.size(); i += code[i] >> 16) {
        const uint32_t op = code[i] & 0xFFFF;
        // The modes follow those of the entry point, the capabilities the first one of the module.
        if (entry != 0 && !modesAdded && op != opEntryPoint && op != opExecutionMode && op != opExecutionModeId) {
            for (const FloatMode& m : modes)
                words.insert(words.end(), {4u << 16 | opExecutionMode, entry, m.mode, m.width});
            modesAdded = true;
        }
        if (op == opEntryPoint)
            entry = code[i + 2];
        words.insert(words.end(), code.begin() + i, code.begin() + i + (code[i] >> 16));
        if (op == opCapability && !capabilitiesAdded) {
            std::set<uint32_t> capabilities;
            for (const FloatMode& m : modes)
                if (capabilities.insert(m.capability).second)
                    words.insert(words.end(), {2u << 16 | opCapability, m.capability});
            capabilitiesAdded = true;
        }
    }
    return words;
}

// Bytes of the workgroup variables of a SPIR-V module, unpadded: the shared arrays a kernel declares, which makePlan mirrors by hand. Variables of other types
// than numbers, vectors and constant-sized arrays of them fail.
int64_t workgroupBytes(std::span<const uint32_t> code) {
    constexpr size_t headerWords = 5;
    constexpr uint32_t opTypeInt = 21;
    constexpr uint32_t opTypeFloat = 22;
    constexpr uint32_t opTypeVector = 23;
    constexpr uint32_t opTypeArray = 28;
    constexpr uint32_t opTypePointer = 32;
    constexpr uint32_t opConstant = 43;
    constexpr uint32_t opVariable = 59;
    constexpr uint32_t storageWorkgroup = 4;
    std::map<uint32_t, int64_t> sizes;
    std::map<uint32_t, uint32_t> constants;
    std::map<uint32_t, uint32_t> pointees;
    int64_t bytes{};
    for (size_t i = headerWords; i < code.size(); i += code[i] >> 16) {
        const std::span<const uint32_t> w = code.subspan(i, code[i] >> 16);
        switch (w[0] & 0xFFFF) {
        case opTypeInt:
        case opTypeFloat:
            sizes[w[1]] = w[2] / 8;
            break;
        case opTypeVector:
            if (sizes.contains(w[2]))
                sizes[w[1]] = sizes[w[2]] * w[3];
            break;
        case opTypeArray:
            if (sizes.contains(w[2]) && constants.contains(w[3]))
                sizes[w[1]] = sizes[w[2]] * constants[w[3]];
            break;
        case opTypePointer:
            pointees[w[1]] = w[3];
            break;
        case opConstant:
            constants[w[2]] = w[3];
            break;
        case opVariable:
            if (w[3] == storageWorkgroup) {
                const auto size = sizes.find(pointees[w[1]]);
                if (size == sizes.end())
                    fail("a shared variable has a type that workgroupBytes cannot size");
                bytes += size->second;
            }
            break;
        default:
            break;
        }
    }
    return bytes;
}

// The statistics of each executable of a pipeline created to capture them, such as its registers and memory.
std::string pipelineStatistics(const Gpu& gpu, const char* name, VkPipeline pipeline) {
    const VkDevice device = gpu.handles.device;
    const VkPipelineInfoKHR info{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
    uint32_t executables{};
    if (gpu.getPipelineExecutables(device, &info, &executables, nullptr) != VK_SUCCESS)
        return {};
    std::vector<VkPipelineExecutablePropertiesKHR> props(executables, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (gpu.getPipelineExecutables(device, &info, &executables, props.data()) != VK_SUCCESS)
        return {};
    std::string s;
    for (uint32_t i = 0; i < executables; ++i) {
        const VkPipelineExecutableInfoKHR executable{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = i};
        uint32_t count{};
        if (gpu.getPipelineStatistics(device, &executable, &count, nullptr) != VK_SUCCESS)
            continue;
        std::vector<VkPipelineExecutableStatisticKHR> stats(count, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (gpu.getPipelineStatistics(device, &executable, &count, stats.data()) != VK_SUCCESS)
            continue;
        s += (s.empty() ? ""s : "\n"s) + name + " (" + props[i].name + "):";
        for (const VkPipelineExecutableStatisticKHR& stat : stats) {
            s += " "s + stat.name + " = ";
            switch (stat.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                s += stat.value.b32 ? "true" : "false";
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                s += std::to_string(stat.value.i64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                s += std::to_string(stat.value.u64);
                break;
            default:
                s += std::to_string(stat.value.f64);
                break;
            }
            s += ";";
        }
    }
    return s;
}

Kernel createKernel(const Gpu& gpu, VSCore* core, const KernelSpec& spec) {
    const VkDevice device = gpu.handles.device;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    uint32_t descriptors{};
    for (const BindingLayout& b : spec.layout) {
        bindings.push_back({.binding = b.binding, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = b.count,
                            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        descriptors += b.count;
    }
    if (descriptors > gpu.maxStorageBuffers)
        fail("the device supports too few storage buffers per shader stage");
    const VkDescriptorSetLayoutCreateInfo setInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                  .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                                  .bindingCount = static_cast<uint32_t>(bindings.size()),
                                                  .pBindings = bindings.data()};
    VkDescriptorSetLayout setLayout{VK_NULL_HANDLE};
    if (gpu.vk->vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout) != VK_SUCCESS)
        fail("failed to create a descriptor set layout");
    Kernel kernel{.setLayout = {device, *gpu.vk, setLayout}, .name = spec.name};

    const VkPushConstantRange range{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = spec.pushSize};
    const VkPipelineLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                .setLayoutCount = 1,
                                                .pSetLayouts = &setLayout,
                                                .pushConstantRangeCount = 1,
                                                .pPushConstantRanges = &range};
    VkPipelineLayout pipelineLayout{VK_NULL_HANDLE};
    if (gpu.vk->vkCreatePipelineLayout(device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS)
        fail("failed to create a pipeline layout");
    kernel.pipelineLayout = {device, *gpu.vk, pipelineLayout};

    std::array<char, errorSize> err{};
    const ShaderPtr shader{gpu.vkapi->compileGPUShader(core, slGLSL, spec.source.c_str(), err.data(), errorSize), {gpu.vkapi}};
    if (!shader)
        fail("shader compilation failed: "s + err.data());
    size_t codeBytes{};
    const uint32_t* code = gpu.vkapi->getGPUShaderCode(shader.get(), &codeBytes);
    if (workgroupBytes({code, codeBytes / sizeof(uint32_t)}) > spec.sharedBytes)
        fail(std::string{spec.name} + " declares more shared memory than its plan accounts for");
    const std::vector<uint32_t> words = withFloatModes({code, codeBytes / sizeof(uint32_t)}, spec.floatModes);

    const VkShaderModuleCreateInfo moduleInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = words.size() * sizeof(uint32_t), .pCode = words.data()};
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .pNext = &moduleInfo, .requiredSubgroupSize = gpu.subgroupSize};
    const VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = gpu.getPipelineStatistics ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : VkPipelineCreateFlags{},
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .pNext = spec.pinSubgroup && gpu.pinSubgroup ? static_cast<const void*>(&subgroupInfo) : &moduleInfo,
                  .flags = spec.pinSubgroup ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : VkPipelineShaderStageCreateFlags{},
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .pName = "main"},
        .layout = pipelineLayout};
    VkPipeline pipeline{VK_NULL_HANDLE};
    if (gpu.vk->vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS)
        fail("failed to create a compute pipeline");
    kernel.pipeline = {device, *gpu.vk, pipeline};
    if (gpu.getPipelineStatistics)
        kernel.statistics = pipelineStatistics(gpu, spec.name, pipeline);
    return kernel;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Recording

// One recording of the filter's exec pool; abandoned unless submitted.
class ExecContext {
public:
    ExecContext(const VSVULKANAPI& vkapi, VSGPUExecPool* pool) : vkapi_{&vkapi} {
        std::array<char, errorSize> err{};
        context_ = vkapi.gpuExecAcquire(pool, err.data(), errorSize);
        if (!context_)
            fail(err.data());
    }
    ExecContext(const ExecContext&) = delete;
    ExecContext& operator=(const ExecContext&) = delete;
    ExecContext(ExecContext&&) = delete;
    ExecContext& operator=(ExecContext&&) = delete;
    ~ExecContext() {
        if (context_)
            vkapi_->gpuExecAbandon(context_);
    }

    VkCommandBuffer commandBuffer() const noexcept { return vkapi_->gpuExecCommandBuffer(context_); }
    void reads(const VSFrame* frame) const noexcept { vkapi_->gpuExecReadsFrame(context_, frame); }
    void writes(VSFrame* frame, int plane) const noexcept { vkapi_->gpuExecWritesPlane(context_, frame, plane); }

    // Hands a per-submission buffer to the context, which destroys it once the submission completes.
    VkBuffer retain(GpuBuffer buffer) const noexcept {
        vkapi_->gpuExecUsesBuffer(context_, buffer.owner.release());
        return buffer.buffer;
    }

    void submit() {
        std::array<char, errorSize> err{};
        if (vkapi_->gpuExecSubmit(std::exchange(context_, nullptr), nullptr, err.data(), errorSize))
            fail(err.data());
    }

private:
    const VSVULKANAPI* vkapi_{};
    VSGPUExecContext* context_{};
};

using PlaneBuffers = std::array<VkBuffer, maxPlanes>;

struct DescriptorWrite {
    uint32_t binding{};
    std::array<VkDescriptorBufferInfo, maxPlanes> buffers{};
    uint32_t count{};
};

DescriptorWrite bindBuffers(uint32_t binding, VkBuffer buffer) {
    return {.binding = binding, .buffers = {{{.buffer = buffer, .range = VK_WHOLE_SIZE}}}, .count = 1};
}

DescriptorWrite bindBuffers(uint32_t binding, const PlaneBuffers& buffers, int planes) {
    DescriptorWrite b{.binding = binding, .count = static_cast<uint32_t>(planes)};
    for (int plane = 0; plane < planes; ++plane)
        b.buffers[plane] = {.buffer = buffers[plane], .range = VK_WHOLE_SIZE};
    return b;
}

struct Groups {
    int x{};
    int y{1};
};

// GPU time of every dispatch and fill from timestamp queries when profiling, logged when the filter is freed. Commands past the capacity go untimed.
class KernelTimer {
public:
    explicit KernelTimer(const Gpu& gpu) : vk_{gpu.vk}, device_{gpu.handles.device}, period_{gpu.timestampPeriod}, names_(capacity / 2) {
        uint32_t families{};
        vk_->vkGetPhysicalDeviceQueueFamilyProperties2(gpu.handles.physicalDevice, &families, nullptr);
        std::vector<VkQueueFamilyProperties2> familyProps(families, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
        vk_->vkGetPhysicalDeviceQueueFamilyProperties2(gpu.handles.physicalDevice, &families, familyProps.data());
        const uint32_t validBits = familyProps[gpu.handles.computeQueueFamily].queueFamilyProperties.timestampValidBits;
        timestampMask_ = validBits >= 64 ? ~uint64_t{} : (uint64_t{1} << validBits) - 1;
        const VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = capacity};
        if (vk_->vkCreateQueryPool(device_, &info, nullptr, &pool_) != VK_SUCCESS)
            fail("failed to create a timestamp query pool");
        vk_->vkResetQueryPool(device_, pool_, 0, capacity);
    }
    KernelTimer(const KernelTimer&) = delete;
    KernelTimer& operator=(const KernelTimer&) = delete;
    KernelTimer(KernelTimer&&) = delete;
    KernelTimer& operator=(KernelTimer&&) = delete;
    ~KernelTimer() { vk_->vkDestroyQueryPool(device_, pool_, nullptr); }

    // The query pair of a dispatch about to be recorded, its first timestamp written.
    std::optional<uint32_t> begin(VkCommandBuffer cmd, const char* name) {
        // Stops counting once full, so that the counter never wraps around to queries already written.
        const uint32_t pair = next_.load(std::memory_order_relaxed) < capacity / 2 ? next_.fetch_add(1, std::memory_order_relaxed) : capacity / 2;
        if (pair >= capacity / 2) {
            untimed_.fetch_add(1, std::memory_order_relaxed);
            return std::nullopt;
        }
        names_[pair] = name;
        vk_->vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, pair * 2);
        return pair;
    }

    void end(VkCommandBuffer cmd, uint32_t pair) const { vk_->vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, pair * 2 + 1); }

    // Average and total time per kernel, and how many commands went untimed; call once every timed submission has completed.
    std::string report() const {
        const uint32_t pairs = std::min(next_.load(), capacity / 2);
        if (pairs == 0)
            return "BM3D profile: no dispatch was timed";
        struct Result {
            uint64_t value;
            uint64_t available;
        };
        std::vector<Result> results(size_t{pairs} * 2);
        vk_->vkGetQueryPoolResults(device_, pool_, 0, pairs * 2, results.size() * sizeof(Result), results.data(), sizeof(Result),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        std::map<std::string_view, std::pair<double, int>> totals;
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const Result& first = results[size_t{pair} * 2];
            const Result& second = results[size_t{pair} * 2 + 1];
            if (first.available && second.available) {
                auto& [ms, count] = totals[names_[pair]];
                ms += static_cast<double>((second.value - first.value) & timestampMask_) * period_ * 1e-6;
                ++count;
            }
        }
        std::string s = "BM3D profile:";
        for (const auto& [name, total] : totals)
            s += "\n  "s.append(name) + ": " + std::to_string(total.first / total.second) + " ms x " + std::to_string(total.second) + " = " +
                 std::to_string(total.first) + " ms";
        if (const uint64_t untimed = untimed_.load(); untimed > 0)
            s += "\n  " + std::to_string(untimed) + " commands recorded past the timer's capacity of " + std::to_string(capacity / 2) + " went untimed";
        return s;
    }

private:
    static constexpr uint32_t capacity = 1 << 18;

    const VSVulkanFunctions* vk_{};
    VkDevice device_{VK_NULL_HANDLE};
    VkQueryPool pool_{VK_NULL_HANDLE};
    float period_{};
    uint64_t timestampMask_{};
    std::atomic<uint32_t> next_{};
    std::atomic<uint64_t> untimed_{};
    std::vector<const char*> names_;
};

class Recorder {
public:
    Recorder(const Gpu& gpu, VkCommandBuffer cmd, KernelTimer* timer) : vk_{gpu.vk}, cmd_{cmd}, timer_{timer} {}

    template <PushConstants Push>
    void dispatch(const Kernel& kernel, std::span<const DescriptorWrite> bindings, const Push& push, Groups groups) const {
        instrument(kernel.name, [&] {
            vk_->vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline.get());
            std::array<VkWriteDescriptorSet, maxBindings> writes{};
            for (size_t i = 0; i < bindings.size(); ++i)
                writes[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                             .dstBinding = bindings[i].binding,
                             .descriptorCount = bindings[i].count,
                             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                             .pBufferInfo = bindings[i].buffers.data()};
            vk_->vkCmdPushDescriptorSet(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipelineLayout.get(), 0, static_cast<uint32_t>(bindings.size()),
                                        writes.data());
            const VkPushConstantsInfo pushInfo{.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                                               .layout = kernel.pipelineLayout.get(),
                                               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                               .size = sizeof(Push),
                                               .pValues = &push};
            vk_->vkCmdPushConstants2(cmd_, &pushInfo);
            vk_->vkCmdDispatch(cmd_, static_cast<uint32_t>(groups.x), static_cast<uint32_t>(groups.y), 1);
        });
    }

    // Orders every compute and transfer access before it against every one after it, including earlier submissions.
    void barrier() const {
        const VkMemoryBarrier2 memoryBarrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                             .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                             .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                             .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                             .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                                              VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
        const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &memoryBarrier};
        vk_->vkCmdPipelineBarrier2(cmd_, &dependency);
    }

    // Timed and labeled too: a dispatch's first timestamp waits for every earlier command, so a fill beside it would otherwise drop out of the profile.
    void zero(VkBuffer buffer, int64_t offset, int64_t size) const {
        instrument("BM3D zero", [&] { vk_->vkCmdFillBuffer(cmd_, buffer, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(size), 0); });
    }

private:
    template <std::invocable Command>
    void instrument(const char* name, Command command) const {
        // Labels name the kernels in GPU captures; the entry points exist only alongside debug utils.
        if (vk_->vkCmdBeginDebugUtilsLabelEXT) {
            const VkDebugUtilsLabelEXT label{.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT, .pLabelName = name};
            vk_->vkCmdBeginDebugUtilsLabelEXT(cmd_, &label);
        }
        const std::optional<uint32_t> timed = timer_ ? timer_->begin(cmd_, name) : std::nullopt;
        command();
        if (timed)
            timer_->end(cmd_, *timed);
        if (vk_->vkCmdEndDebugUtilsLabelEXT)
            vk_->vkCmdEndDebugUtilsLabelEXT(cmd_);
    }

    const VSVulkanFunctions* vk_{};
    VkCommandBuffer cmd_{};
    KernelTimer* timer_{};
};

PlaneBuffers framePlanes(const Gpu& gpu, const VSFrame* frame, int planes) {
    PlaneBuffers buffers{};
    for (int plane = 0; plane < planes; ++plane) {
        VSVulkanPlaneInfo info{};
        if (gpu.vkapi->getGPUPlane(frame, plane, &info))
            fail("the frame is not GPU resident");
        if (info.bufferSize > static_cast<VkDeviceSize>(gpu.maxStorageRange))
            fail("a frame plane of " + std::to_string(info.bufferSize) + " bytes exceeds the device's storage buffer range");
        buffers[plane] = info.buffer;
    }
    return buffers;
}

// VapourSynth lays out planes of one size with one stride, which the convert and normalize kernels take for every plane of a stage they do not reduce.
uint32_t elementStride(const VSAPI& vsapi, const VSFrame* frame, int plane) {
    return static_cast<uint32_t>(vsapi.getStride(frame, plane) / vsapi.getVideoFrameFormat(frame)->bytesPerSample);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Filter

constexpr std::array<BindingLayout, 3> blockMatchLayout{{{bindWindow, 1}, {bindMatches, 1}, {bindCounts, 1}}};

// Working buffers of one window of converted frames, one accumulation of estimates and one batch of matches.
struct WorkBuffers {
    PlaneBuffers srcWindow{};
    PlaneBuffers refWindow{};
    PlaneBuffers acc{};
    VkBuffer matches{VK_NULL_HANDLE};
    VkBuffer counts{VK_NULL_HANDLE};
    VkBuffer scratch{VK_NULL_HANDLE};
};

// The descriptor writes of the filter kernel, whose bindings and counts also make its layout.
std::vector<DescriptorWrite> filterBindings(const Params& p, const Plan& plan, const WorkBuffers& work, VkBuffer cosTable) {
    std::vector<DescriptorWrite> bindings{bindBuffers(bindFilterSrc, work.srcWindow, plan.planes)};
    if (p.wiener)
        bindings.push_back(bindBuffers(bindFilterRef, work.refWindow, plan.planes));
    bindings.insert(bindings.end(), {bindBuffers(bindFilterMatches, work.matches), bindBuffers(bindFilterCounts, work.counts),
                                     bindBuffers(bindFilterAcc, work.acc, plan.planes)});
    if (plan.globalGroup)
        bindings.push_back(bindBuffers(bindFilterScratch, work.scratch));
    if (plan.pingpong)
        bindings.push_back(bindBuffers(bindFilterCos, cosTable));
    return bindings;
}

std::vector<BindingLayout> filterLayout(const Params& p, const Plan& plan) {
    std::vector<BindingLayout> layout;
    for (const DescriptorWrite& b : filterBindings(p, plan, {}, VK_NULL_HANDLE))
        layout.push_back({b.binding, b.count});
    return layout;
}

// The kernel names of a stage, as profiles and GPU captures show them.
struct KernelNames {
    const char* convert{};
    const char* blockMatch{};
    const char* filter{};
    const char* normalize{};
};

constexpr KernelNames kernelNames{"BM3D convert", "BM3D blockMatch", "BM3D filter", "BM3D normalize"};
constexpr KernelNames chromaKernelNames{"BM3D chromaConvert", "BM3D chromaBlockMatch", "BM3D chromaFilter", "BM3D chromaNormalize"};

// The planes filtered at one size with the groups of one block matching (see StagePlanes), by kernels of their own.
struct Stage {
    StagePlanes planes{};
    Params params; // activeMask holds the planes the stage filters
    Plan plan;
    Kernel convert;
    Kernel blockMatch;
    Kernel filter;
    Kernel normalize;
};

// Sub-sampled YUV input takes a luma and a chroma stage, each where it has planes to filter; other input a single stage.
std::vector<Stage> makeStages(const Params& p, const VSVideoInfo& vi, const Gpu& gpu) {
    std::vector<Stage> stages;
    const auto add = [&](StagePlanes planes, uint32_t mask) {
        Params stageParams = p;
        stageParams.activeMask &= mask;
        if (stageParams.activeMask != 0)
            stages.push_back({.planes = planes, .params = stageParams, .plan = makePlan(stageParams, vi, planes, gpu)});
    };
    if (vi.format.colorFamily == cfYUV && (vi.format.subSamplingW > 0 || vi.format.subSamplingH > 0)) {
        add(StagePlanes::luma, 1);
        add(StagePlanes::chroma, 6);
    } else {
        add(StagePlanes::all, 7);
    }
    return stages;
}

// One reference frame's block matching and filtering, over window frames [firstFrame, firstFrame + numFrames) of which the reference frame is the cur-th;
// estimates land in frames from activeLo on only.
struct Step {
    int firstFrame{};
    int numFrames{1};
    int cur{};
    int activeLo{};
};

// Temporal filtering scatters the estimates of reference frame m into frames m - radius .. m + radius. Accumulators of those frames live in a ring, so each
// source frame is converted once and each frame is retired once all of its reference frames have been processed, emitted then if it is requested; at the end of
// the clip, frames past the request wait for their own. A backward cursor mirrors all of this, its frames counting down. getFrame runs fmUnordered, which
// serializes every access to this state.
struct TemporalCursor {
    bool valid{};
    bool backward{};
    bool steppedBack{};
    int nextRef{};
    int nextRetire{};
    int nextConvert{};
};

class Filter {
public:
    Filter(NodePtr node, NodePtr refNode, const Params& params, const Gpu& gpu, VSCore* core, const VSAPI& vsapi)
        : vsapi_{&vsapi}, node_{std::move(node)}, refNode_{std::move(refNode)}, vi_{*vsapi.getVideoInfo(node_.get())}, params_{params}, gpu_{gpu},
          stages_{makeStages(params_, vi_, gpu_)}, timer_{profilingRequested() ? std::make_unique<KernelTimer>(gpu_) : nullptr}, pool_{createPool(core)} {
        // A chroma stage binds the full-size luma plane, which outgrows its working buffers; VapourSynth pads its rows to a host-dependent alignment.
        if (stages_.back().planes == StagePlanes::chroma) {
            const FramePtr probe{vsapi.newVideoFrame(&vi_.format, vi_.width, 1 << vi_.format.subSamplingH, nullptr, core), {&vsapi}};
            const int64_t lumaBytes = vsapi.getStride(probe.get(), 0) * vi_.height;
            if (lumaBytes > gpu_.maxStorageRange)
                fail("a frame plane of " + std::to_string(lumaBytes) + " bytes exceeds the device's storage buffer range");
        }
        // Working buffers come before the kernels, so that sizes past the device's limits fail without compiling them.
        if (temporal())
            persistent_ = createWorkBuffers([&](int64_t bytes) { return persistentBuffers_.emplace_back(createBuffer(gpu_, core, bytes)).buffer; });
        else // Spatial filters create their working buffers per frame, so only their sizes are checked here.
            createWorkBuffers([this](int64_t bytes) {
                checkBufferSize(gpu_, bytes);
                return VkBuffer{VK_NULL_HANDLE};
            });
        // INF marks rejected candidates and NaN distances must fail the threshold, but without SignedZeroInfNanPreserve for 32-bit floats a driver may assume
        // neither occurs (AMDVLK marks float operations nnan). Half precision input keeps its subnormal samples through the loads and stores even where the
        // math is single precision.
        std::vector<FloatMode> modes{{modeSignedZeroInfNanPreserve, capabilitySignedZeroInfNanPreserve, 32}};
        if (stages_.front().plan.fp16Input) {
            for (const uint32_t width : gpu_.fp16DenormPreserve)
                modes.push_back({modeDenormPreserve, capabilityDenormPreserve, width});
            for (const uint32_t width : gpu_.fp16RoundingRTE)
                modes.push_back({modeRoundingModeRTE, capabilityRoundingModeRTE, width});
        }
        for (Stage& stage : stages_) {
            const KernelNames& names = stage.planes == StagePlanes::chroma ? chromaKernelNames : kernelNames;
            const Plan& plan = stage.plan;
            const std::string preamble = buildPreamble(stage.params, plan, gpu_);
            const auto kernelSource = [&preamble](std::string_view kernel) { return preamble + std::string{shader::common} + std::string{kernel}; };
            const auto planes = static_cast<uint32_t>(plan.planes);
            const std::array<BindingLayout, 3> imageLayout{{{bindIn, planes}, {bindOut, planes}, {bindSrcWindow, planes}}};
            stage.convert = createKernel(
                gpu_, core, {names.convert, kernelSource(shader::convert), std::span{imageLayout}.first(2), sizeof(ConvertPush), false, modes, 0});
            stage.blockMatch = createKernel(
                gpu_, core, {names.blockMatch, kernelSource(shader::blockMatch), blockMatchLayout, sizeof(BlockMatchPush), true, modes, plan.bmShared});
            stage.filter = createKernel(gpu_, core,
                                        {names.filter, filterSource(stage.params, preamble, plan.zScalar, plan.globalGroup), filterLayout(stage.params, plan),
                                         sizeof(FilterPush), true, modes, plan.filterShared});
            stage.normalize = createKernel(
                gpu_, core, {names.normalize, kernelSource(shader::normalize), imageLayout, sizeof(NormalizePush), false, modes, plan.normalizeShared});
        }
        for (const Stage& stage : stages_)
            for (const Kernel* kernel : {&stage.convert, &stage.blockMatch, &stage.filter, &stage.normalize})
                if (!kernel->statistics.empty())
                    vsapi.logMessage(mtInformation, kernel->statistics.c_str(), core);
        // The cos table depends on the block and group sizes alone, which every stage shares.
        if (stages_.front().plan.pingpong)
            uploadCosTable(core);
    }

    std::vector<VSFilterDependency> dependencies() const {
        std::vector<VSFilterDependency> deps{{node_.get(), temporal() ? rpGeneral : rpStrictSpatial}};
        if (refNode_)
            deps.push_back({refNode_.get(), temporal() ? rpGeneral : rpStrictSpatial});
        return deps;
    }

    const VSVideoInfo& videoInfo() const noexcept { return vi_; }
    bool temporal() const noexcept { return params_.radius > 0; }

    // Requests the source frames of frame n, which getSources takes, and marks n pending for temporalFrame.
    void request(int n, VSFrameContext* frameCtx) {
        if (temporal())
            pending_.insert(n);
        const auto [lo, hi] = frameSpan(n, params_.radius * 2);
        for (int f = lo; f <= hi; ++f) {
            vsapi_->requestFrameFilter(f, node_.get(), frameCtx);
            if (refNode_)
                vsapi_->requestFrameFilter(f, refNode_.get(), frameCtx);
        }
    }

    // Forgets a request for frame n that ends without temporalFrame returning it, so that the ring no longer emits n for it.
    void forget(int n) noexcept {
        if (!temporal())
            return;
        endRequest(n);
        if (!pending_.contains(n))
            emitted_.erase(n);
    }

    // Sigma and th_mse are normalized by the matrix, so opponent color space input must be filtered with matrix=100. Like the CPU implementation, which checks
    // the frame of each reference block, a temporal estimate checks the frames of the reference blocks it aggregates.
    void checkMatrix(int n, VSFrameContext* frameCtx) const {
        if (params_.matrix == matrixOPP)
            return;
        const auto [lo, hi] = frameSpan(n, params_.radius);
        for (int f = lo; f <= hi; ++f) {
            const FramePtr src{vsapi_->getFrameFilter(f, node_.get(), frameCtx), {vsapi_}};
            int err{};
            if (vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(src.get()), "BM3D_OPP", 0, &err) == 1)
                fail("the input frame property \"BM3D_OPP=1\" indicates opponent color space input, \"matrix=100\" must be specified");
        }
    }

    OutFramePtr spatialFrame(int n, VSFrameContext* frameCtx, VSCore* core) const;
    FramePtr temporalFrame(int n, VSFrameContext* frameCtx, VSCore* core);

    // Waits out every submission and returns the VSGPUDrainResult, logging any failure.
    int drain(VSCore* core) const {
        std::array<char, errorSize> err{};
        const int drained = gpu_.vkapi->gpuExecPoolWaitIdle(pool_.get(), err.data(), errorSize);
        if (drained != gdDrained)
            vsapi_->logMessage(mtWarning, err.data(), core);
        return drained;
    }

    // Logs the kernel times once every submission has completed, when profiling.
    void reportProfile(VSCore* core) const {
        if (timer_)
            vsapi_->logMessage(mtInformation, timer_->report().c_str(), core);
    }

    void freeNodes() noexcept {
        node_.reset();
        refNode_.reset();
    }

private:
    struct Sources {
        int lo{};
        std::vector<FramePtr> src;
        std::vector<FramePtr> ref;
    };

    // The planes of a stage's source window anything reads, as a mask: all of RGB input, whose normalization takes the unfiltered planes from it, else the
    // filtered planes and plane 0, unless block matching takes the reference window.
    static uint32_t srcPlanes(const Stage& stage) {
        return stage.plan.opp ? (1u << stage.plan.planes) - 1 : stage.params.activeMask | (stage.params.wiener ? 0u : 1u);
    }

    // The planes of a stage's reference window anything reads, as a mask: plane 0 for block matching and the filtered planes.
    static uint32_t refPlanes(const Stage& stage) { return stage.params.activeMask | 1u; }

    // RGB input writes every plane back from the opponent color space; other input shares its unfiltered planes with the source frame.
    bool writesPlane(int plane) const { return vi_.format.colorFamily == cfRGB || (params_.activeMask >> plane & 1) != 0; }

    PoolPtr createPool(VSCore* core) const {
        std::array<char, errorSize> err{};
        PoolPtr pool{gpu_.vkapi->createGPUExecPool(core, vqCompute, err.data(), errorSize), {gpu_.vkapi}};
        if (!pool)
            fail(err.data());
        return pool;
    }

    // Frames center - reach .. center + reach within the clip, computed without overflow near INT_MAX.
    std::pair<int, int> frameSpan(int center, int reach) const { return {std::max(center - reach, 0), center + std::min(reach, vi_.numFrames - 1 - center)}; }

    Sources getSources(int n, VSFrameContext* frameCtx) const;
    void uploadCosTable(VSCore* core);
    template <typename Make> requires std::is_invocable_r_v<VkBuffer, Make&, int64_t>
    std::vector<WorkBuffers> createWorkBuffers(Make buffer) const;
    void recordConvert(const Recorder& rec, const ExecContext& ctx, std::span<const WorkBuffers> works, const Sources& sources, int frame) const;
    void recordStep(const Recorder& rec, std::span<const WorkBuffers> works, const Step& step) const;
    void recordNormalize(const Recorder& rec, const ExecContext& ctx, std::span<const WorkBuffers> works, VSFrame* dst, int frame) const;
    void zeroAcc(const Recorder& rec, std::span<const WorkBuffers> works, int frame) const;
    OutFramePtr newFrame(const VSFrame* src, VSCore* core) const;
    bool canContinue(int n) const;
    TemporalCursor restart(int n, bool backward) const;

    void endRequest(int n) noexcept {
        if (const auto it = pending_.find(n); it != pending_.end())
            pending_.erase(it);
    }

    const VSAPI* vsapi_{};
    NodePtr node_;
    NodePtr refNode_;
    VSVideoInfo vi_{};
    Params params_;
    Gpu gpu_;
    std::vector<Stage> stages_;
    GpuBuffer cosTable_;
    std::vector<GpuBuffer> persistentBuffers_;
    std::vector<WorkBuffers> persistent_; // per stage
    TemporalCursor cursor_;
    // Frames emitted ahead, each for the pending requests that take it or forget it.
    std::map<int, FramePtr> emitted_;
    // Frames requested and not yet returned, once per request (VapourSynth does not merge external ones); besides n, the cursor emits only frames in it.
    std::multiset<int> pending_;
    std::unique_ptr<KernelTimer> timer_;
    // Declared last so that it is destroyed first: freeing the pool drains every submission still using the members above.
    PoolPtr pool_;
};

Filter::Sources Filter::getSources(int n, VSFrameContext* frameCtx) const {
    const auto [lo, hi] = frameSpan(n, params_.radius * 2);
    Sources sources{.lo = lo};
    sources.src.reserve(static_cast<size_t>(hi - lo + 1));
    sources.ref.reserve(refNode_ ? static_cast<size_t>(hi - lo + 1) : 0);
    for (int f = lo; f <= hi; ++f) {
        sources.src.emplace_back(vsapi_->getFrameFilter(f, node_.get(), frameCtx), FrameDeleter{vsapi_});
        if (refNode_)
            sources.ref.emplace_back(vsapi_->getFrameFilter(f, refNode_.get(), frameCtx), FrameDeleter{vsapi_});
    }
    return sources;
}

void Filter::uploadCosTable(VSCore* core) {
    const std::vector<float> values = buildCosTable(params_);
    const auto bytes = static_cast<int64_t>(values.size() * sizeof(float));
    cosTable_ = createBuffer(gpu_, core, bytes);

    std::array<char, errorSize> err{};
    VSVulkanBufferInfo stagingInfo{};
    BufferPtr staging{gpu_.vkapi->createGPUBuffer(core, static_cast<VkDeviceSize>(bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, &stagingInfo,
                                                  err.data(), errorSize), {gpu_.vkapi}};
    if (!staging)
        fail(err.data());
    std::ranges::copy(values, std::span{static_cast<float*>(stagingInfo.mapped), values.size()}.begin());

    ExecContext ctx{*gpu_.vkapi, pool_.get()};
    const VkBuffer src = ctx.retain({std::move(staging), stagingInfo.buffer});
    const VkBufferCopy2 region{.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = static_cast<VkDeviceSize>(bytes)};
    const VkCopyBufferInfo2 copy{
        .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, .srcBuffer = src, .dstBuffer = cosTable_.buffer, .regionCount = 1, .pRegions = &region};
    gpu_.vk->vkCmdCopyBuffer2(ctx.commandBuffer(), &copy);
    Recorder{gpu_, ctx.commandBuffer(), nullptr}.barrier();
    ctx.submit();
    if (const int drained = gpu_.vkapi->gpuExecPoolWaitIdle(pool_.get(), err.data(), errorSize); drained != gdDrained) {
        // A copy that may still be running keeps its destination: the table is leaked rather than destroyed.
        if (!vsGPUDrainSafeToDestroy(drained))
            cosTable_.owner.release();
        fail(err.data());
    }
}

// The working buffers of each stage for its plan.slots frames, each made by buffer from its size in bytes, which returns its handle.
template <typename Make> requires std::is_invocable_r_v<VkBuffer, Make&, int64_t>
std::vector<WorkBuffers> Filter::createWorkBuffers(Make buffer) const {
    std::vector<WorkBuffers> works;
    for (const Stage& stage : stages_) {
        const Plan& plan = stage.plan;
        WorkBuffers& work = works.emplace_back();
        for (int plane = 0; plane < plan.planes; ++plane) {
            if ((srcPlanes(stage) >> plane & 1) != 0)
                work.srcWindow[plane] = buffer(windowBytes(stage.params, plan));
            if (params_.wiener && (refPlanes(stage) >> plane & 1) != 0)
                work.refWindow[plane] = buffer(windowBytes(stage.params, plan));
        }
        for (const int plane : plan.activePlanes)
            work.acc[plane] = buffer(accSlotBytes(plan) * plan.slots);
        // Planes nothing reads get no window or accumulator: their descriptors take the first plane's that has one, which no kernel touches for them.
        for (PlaneBuffers* planes : {&work.srcWindow, &work.refWindow, &work.acc}) {
            const auto first = std::ranges::find_if(*planes, [](VkBuffer b) { return b != VK_NULL_HANDLE; });
            if (first != planes->end())
                std::ranges::replace(std::span{*planes}.first(static_cast<size_t>(plan.planes)), VkBuffer{VK_NULL_HANDLE}, VkBuffer{*first});
        }
        work.matches = buffer(batchRefs(plan) * stage.params.groupSize * matchBytes(stage.params));
        work.counts = buffer(batchRefs(plan) * countBytes);
        if (plan.globalGroup)
            work.scratch = buffer(plan.groupBytes * plan.filterGroupsX * static_cast<int64_t>(plan.activePlanes.size()));
    }
    return works;
}

// Converts source frame `frame` into its window slots of each stage.
void Filter::recordConvert(const Recorder& rec, const ExecContext& ctx, std::span<const WorkBuffers> works, const Sources& sources, int frame) const {
    const auto convert = [&](const VSFrame* src, bool ref) {
        ctx.reads(src);
        for (size_t s = 0; s < stages_.size(); ++s) {
            const Stage& stage = stages_[s];
            const Plan& plan = stage.plan;
            const PlaneBuffers& window = ref ? works[s].refWindow : works[s].srcWindow;
            const std::array bindings{bindBuffers(bindIn, framePlanes(gpu_, src, plan.planes), plan.planes), bindBuffers(bindOut, window, plan.planes)};
            const ConvertPush push{.srcStride = elementStride(*vsapi_, src, plan.planes - 1),
                                   .lumaStride = elementStride(*vsapi_, src, 0),
                                   .frame = static_cast<uint32_t>(frame),
                                   .planes = ref ? refPlanes(stage) : srcPlanes(stage)};
            rec.dispatch(stage.convert, bindings, push, {divCeil(plan.width, imageTile), divCeil(plan.height, imageTile)});
        }
    };
    convert(sources.src[frame - sources.lo].get(), false);
    if (params_.wiener)
        convert(sources.ref[frame - sources.lo].get(), true);
}

void Filter::recordStep(const Recorder& rec, std::span<const WorkBuffers> works, const Step& step) const {
    std::vector<std::array<DescriptorWrite, 3>> bmBindings;
    std::vector<std::vector<DescriptorWrite>> bindings;
    int batches = 0;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const Stage& stage = stages_[s];
        const WorkBuffers& work = works[s];
        const PlaneBuffers& matchWindow = params_.wiener ? work.refWindow : work.srcWindow;
        bmBindings.push_back({bindBuffers(bindWindow, matchWindow[0]), bindBuffers(bindMatches, work.matches), bindBuffers(bindCounts, work.counts)});
        bindings.push_back(filterBindings(stage.params, stage.plan, work, cosTable_.buffer));
        batches = std::max(batches, divCeil(stage.plan.refRows, stage.plan.batchRows));
    }

    // Each batch records a kernel of every stage that has rows left in it before the barrier, so that the stages overlap.
    for (int batch = 0; batch < batches; ++batch) {
        const auto record = [&]<typename D>(D dispatch) requires std::invocable<D&, size_t&, const Plan&, const int&, const int&> {
            for (size_t s = 0; s < stages_.size(); ++s) {
                const Plan& plan = stages_[s].plan;
                if (const int row0 = batch * plan.batchRows; row0 < plan.refRows)
                    dispatch(s, plan, row0, std::min(plan.batchRows, plan.refRows - row0));
            }
            rec.barrier();
        };
        record([&](size_t s, const Plan& plan, int row0, int rows) {
            const int refCount = rows * plan.refCols;
            const BlockMatchPush push{.firstFrame = static_cast<uint32_t>(step.firstFrame),
                                      .numFrames = static_cast<uint32_t>(step.numFrames),
                                      .cur = static_cast<uint32_t>(step.cur),
                                      .refBase = static_cast<uint32_t>(row0 * plan.refCols),
                                      .refCount = static_cast<uint32_t>(refCount)};
            rec.dispatch(stages_[s].blockMatch, bmBindings[s], push, {std::min(divCeil(refCount, plan.bmSubgroups), gpu_.maxGroupCountX)});
        });
        record([&](size_t s, const Plan& plan, int row0, int rows) {
            const FilterPush push{.firstFrame = static_cast<uint32_t>(step.firstFrame),
                                  .activeLo = static_cast<uint32_t>(step.activeLo),
                                  .cur = static_cast<uint32_t>(step.cur),
                                  .refRow0 = static_cast<uint32_t>(row0),
                                  .refRows = static_cast<uint32_t>(rows)};
            const auto groups = static_cast<int>(std::min<int64_t>(plan.filterGroupsX, batchTiles(plan, rows)));
            rec.dispatch(stages_[s].filter, bindings[s], push, {groups, static_cast<int>(plan.activePlanes.size())});
        });
    }
}

// Writes the estimate of `frame`, held in its accumulator slots, to the planes of dst the filter writes; those of RGB input left unfiltered are taken from its
// window slot.
void Filter::recordNormalize(const Recorder& rec, const ExecContext& ctx, std::span<const WorkBuffers> works, VSFrame* dst, int frame) const {
    for (int plane = 0; plane < vi_.format.numPlanes; ++plane)
        if (writesPlane(plane))
            ctx.writes(dst, plane);
    for (size_t s = 0; s < stages_.size(); ++s) {
        const Stage& stage = stages_[s];
        const Plan& plan = stage.plan;
        // Planes the stage does not write take the descriptor of one it writes.
        PlaneBuffers out = framePlanes(gpu_, dst, plan.planes);
        for (int plane = 0; plane < plan.planes; ++plane)
            if (!plan.opp && (stage.params.activeMask >> plane & 1) == 0)
                out[plane] = out[plan.activePlanes.front()];
        const std::array bindings{bindBuffers(bindIn, works[s].acc, plan.planes), bindBuffers(bindOut, out, plan.planes),
                                  bindBuffers(bindSrcWindow, works[s].srcWindow, plan.planes)};
        const NormalizePush push{.dstStride = elementStride(*vsapi_, dst, plan.planes - 1), .frame = static_cast<uint32_t>(frame)};
        rec.dispatch(stage.normalize, bindings, push, {divCeil(plan.width, imageTile), divCeil(plan.height, imageTile)});
    }
}

// Clears the accumulator slots of `frame`, of the filtered planes.
void Filter::zeroAcc(const Recorder& rec, std::span<const WorkBuffers> works, int frame) const {
    for (size_t s = 0; s < stages_.size(); ++s) {
        const Plan& plan = stages_[s].plan;
        for (const int plane : plan.activePlanes)
            rec.zero(works[s].acc[plane], accSlotBytes(plan) * (frame % plan.slots), accSlotBytes(plan));
    }
}

// A new frame taking its properties from src, with which it shares the planes the filter does not write.
OutFramePtr Filter::newFrame(const VSFrame* src, VSCore* core) const {
    std::array<const VSFrame*, maxPlanes> planeSrc{};
    bool shares = false;
    for (int plane = 0; plane < vi_.format.numPlanes; ++plane) {
        if (!writesPlane(plane)) {
            planeSrc[plane] = src;
            shares = true;
        }
    }
    if (!shares)
        return OutFramePtr{gpu_.vkapi->newGPUVideoFrame(&vi_.format, vi_.width, vi_.height, src, core), {vsapi_}};
    constexpr std::array<int, maxPlanes> planes{0, 1, 2};
    return OutFramePtr{vsapi_->newVideoFrame2(&vi_.format, vi_.width, vi_.height, planeSrc.data(), planes.data(), src, core), {vsapi_}};
}

OutFramePtr Filter::spatialFrame(int n, VSFrameContext* frameCtx, VSCore* core) const {
    const Sources sources = getSources(n, frameCtx);
    OutFramePtr dst = newFrame(sources.src[0].get(), core);

    ExecContext ctx{*gpu_.vkapi, pool_.get()};
    const std::vector<WorkBuffers> work = createWorkBuffers([&](int64_t bytes) { return ctx.retain(createBuffer(gpu_, core, bytes)); });
    const Recorder rec{gpu_, ctx.commandBuffer(), timer_.get()};
    zeroAcc(rec, work, n);
    recordConvert(rec, ctx, work, sources, n);
    rec.barrier();
    recordStep(rec, work, {});
    recordNormalize(rec, ctx, work, dst.get(), n);
    ctx.submit();
    return dst;
}

bool Filter::canContinue(int n) const {
    const int dir = cursor_.backward ? -1 : 1;
    return cursor_.valid && dir * n >= dir * cursor_.nextRetire && dir * (cursor_.nextRef - n) >= -params_.radius;
}

// Restarts the ring so that frame n is the first complete one; only the clip's first frame in the cursor's direction needs no reference frames before it.
TemporalCursor Filter::restart(int n, bool backward) const {
    const auto edge = [&](int f) {
        const auto [lo, hi] = frameSpan(f, params_.radius);
        return backward ? hi : lo;
    };
    const int first = edge(n);
    const int clipStart = backward ? vi_.numFrames - 1 : 0;
    const int firstComplete = first == clipStart ? clipStart : first + (backward ? -params_.radius : params_.radius);
    // The first step reads window frames from edge(first) on.
    return {.valid = true, .backward = backward, .nextRef = first, .nextRetire = firstComplete, .nextConvert = edge(first)};
}

FramePtr Filter::temporalFrame(int n, VSFrameContext* frameCtx, VSCore* core) {
    // Another request for n that is still pending gets the same frame.
    const bool shared = pending_.count(n) > 1;
    if (const auto it = emitted_.find(n); it != emitted_.end()) {
        FramePtr frame = shared ? FramePtr{vsapi_->addFrameRef(it->second.get()), {vsapi_}} : std::move(it->second);
        if (!shared)
            emitted_.erase(it);
        endRequest(n);
        return frame;
    }

    const int radius = params_.radius;
    const int last = vi_.numFrames - 1;
    const Sources sources = getSources(n, frameCtx);

    ExecContext ctx{*gpu_.vkapi, pool_.get()};
    const Recorder rec{gpu_, ctx.commandBuffer(), timer_.get()};
    rec.barrier();
    // The cursor is committed only once the submission is made, so a failure leaves a restart for the next call. A request for one of the radius * 2 + 1 frames
    // before the one a forward cursor served last steps back, the strides a backward cursor continues over; the second such step in a row restarts backward, as
    // a previewer stepping or paging back requests.
    const int behind = cursor_.nextRetire - 1 - n;
    const bool stepBack = cursor_.valid && !cursor_.backward && behind >= 1 && behind <= radius * 2 + 1;
    TemporalCursor cursor = canContinue(n) ? cursor_ : restart(n, stepBack && cursor_.steppedBack);
    cursor.steppedBack = stepBack;
    cursor_.valid = false;
    const int dir = cursor.backward ? -1 : 1;
    const int lastRef = cursor.backward ? 0 : last;

    FramePtr result;
    std::map<int, FramePtr> ahead;
    while (dir * cursor.nextRetire <= dir * n) {
        const int m = cursor.nextRef;
        if (dir * m <= dir * lastRef) {
            cursor.nextRef += dir;
            const auto [firstFrame, lastFrame] = frameSpan(m, radius);
            const int newest = cursor.backward ? firstFrame : lastFrame;
            // A slot is cleared as its frame comes in rather than as the frame before it retires: a restart brings in frames before its first complete one in
            // the cursor's direction, which are never normalized (backward, they take estimates), so their slots stay uncleared until the next frame in them
            // comes in. The fills go ahead of the converts: one timed right after a dispatch can measure a negative time.
            for (int f = cursor.nextConvert; dir * f <= dir * newest; f += dir)
                if (dir * f >= dir * cursor.nextRetire)
                    zeroAcc(rec, persistent_, f);
            for (; dir * cursor.nextConvert <= dir * newest; cursor.nextConvert += dir)
                recordConvert(rec, ctx, persistent_, sources, cursor.nextConvert);
            rec.barrier();

            // Frames below nextRetire are retired, or after a forward restart lack earlier reference frames.
            recordStep(rec, persistent_, {.firstFrame = firstFrame, .numFrames = lastFrame - firstFrame + 1, .cur = m - firstFrame,
                                          .activeLo = cursor.backward ? firstFrame : std::max(firstFrame, cursor.nextRetire)});
        }

        // A frame no request waits for, or one already emitted ahead for its requests, is retired without a normalization. Once the last reference frame is in,
        // the frames past n stay complete in the ring for their own requests. Backward, the bound is capped past the last frame to avoid overflow near INT_MAX.
        const int retireEnd = dir * m >= dir * lastRef ? n : cursor.backward ? m + std::min(radius, last + 1 - m) : m - radius;
        for (; dir * cursor.nextRetire <= dir * retireEnd; cursor.nextRetire += dir) {
            const int f = cursor.nextRetire;
            if (f == n || (pending_.contains(f) && !emitted_.contains(f))) {
                OutFramePtr dst = newFrame(sources.src[f - sources.lo].get(), core);
                recordNormalize(rec, ctx, persistent_, dst.get(), f);
                rec.barrier();
                if (f == n)
                    result = std::move(dst);
                else
                    ahead.emplace(f, std::move(dst));
            }
        }
    }
    if (shared)
        ahead.emplace(n, FramePtr{vsapi_->addFrameRef(result.get()), {vsapi_}});
    ctx.submit();
    cursor_ = cursor;

    // Nothing may throw past the submission, after which the cursor is past the frames emitted ahead: merging moves the nodes allocated above, for frames
    // emitted_ does not hold yet.
    emitted_.merge(ahead);
    endRequest(n);
    return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// VapourSynth callbacks

const VSFrame* VS_CC filterGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                    const VSAPI* vsapi) noexcept {
    auto& d = *static_cast<Filter*>(instanceData);
    try {
        if (activationReason == arInitial) {
            d.request(n, frameCtx);
            return nullptr;
        }
        if (activationReason == arAllFramesReady) {
            d.checkMatrix(n, frameCtx);
            return (d.temporal() ? d.temporalFrame(n, frameCtx, core) : d.spatialFrame(n, frameCtx, core)).release();
        }
    } catch (const std::exception& e) {
        vsapi->setFilterError(e.what(), frameCtx);
    } catch (...) {
        vsapi->setFilterError("BM3D: unknown error", frameCtx);
    }
    // A request that failed at arInitial was never registered, and the core calls its context no more.
    if (activationReason != arInitial)
        d.forget(n);
    return nullptr;
}

void VS_CC filterFree(void* instanceData, VSCore* core, const VSAPI* vsapi) noexcept {
    std::unique_ptr<Filter> d{static_cast<Filter*>(instanceData)};
    const int drained = d->drain(core);
    // Submissions that may still be running keep the GPU objects they use: the filter is leaked rather than destroyed.
    if (!vsGPUDrainSafeToDestroy(drained)) {
        d.release()->freeNodes();
        return;
    }
    // A lost device has no timestamps to report.
    if (drained != gdDrained)
        return;
    try {
        d->reportProfile(core);
    } catch (const std::exception& e) {
        vsapi->logMessage(mtWarning, e.what(), core);
    }
}

void checkClip(const VSVideoInfo& vi, std::string_view name) {
    if (!vsh::isConstantVideoFormat(&vi))
        fail(std::string{name} + " must have a constant format and dimensions");
    if ((vi.format.colorFamily != cfGray && vi.format.colorFamily != cfRGB && vi.format.colorFamily != cfYUV) || vi.format.sampleType != stFloat)
        fail(std::string{name} + " must be Gray, RGB or YUV of 16/32-bit float");
    if (vi.width > maxDimension || vi.height > maxDimension)
        fail(std::string{name} + " must not exceed " + std::to_string(maxDimension) + " in width or height");
}

void VS_CC filterCreate(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) noexcept {
    try {
        NodePtr node{vsapi->mapGetNode(in, "clip", 0, nullptr), {vsapi}};
        const VSVideoInfo& vi = *vsapi->getVideoInfo(node.get());
        checkClip(vi, "clip");

        int err{};
        NodePtr refNode{vsapi->mapGetNode(in, "ref", 0, &err), {vsapi}};
        if (refNode) {
            const VSVideoInfo& rvi = *vsapi->getVideoInfo(refNode.get());
            checkClip(rvi, "ref");
            if (!vsh::isSameVideoInfo(&rvi, &vi) || rvi.numFrames != vi.numFrames)
                fail("ref must have the same format, dimensions and number of frames as clip");
        }

        const Params params = parseParams(ArgReader{*in, *vsapi}, vi, refNode != nullptr);
        if (params.activeMask == 0) {
            vsapi->mapConsumeNode(out, "clip", node.release(), maAppend);
            return;
        }

        auto d = std::make_unique<Filter>(std::move(node), std::move(refNode), params, queryGpu(core, *vsapi), core, *vsapi);
        const std::vector<VSFilterDependency> deps = d->dependencies();
        VSNode* filterNode = vsapi->createVideoFilterEx2("BM3D", &d->videoInfo(), filterGetFrame, filterFree, d->temporal() ? fmUnordered : fmParallel,
                                                         ffGPUOutput, deps.data(), static_cast<int>(deps.size()), d.get(), core);
        if (!filterNode)
            fail("failed to create the filter");
        d.release();
        vsapi->mapConsumeNode(out, "clip", filterNode, maAppend);
    } catch (const std::exception& e) {
        vsapi->mapSetError(out, e.what());
    } catch (...) {
        vsapi->mapSetError(out, "BM3D: unknown error");
    }
}

} // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) noexcept {
    vspapi->configPlugin("com.holywu.bm3dvk2",
                         "bm3dvk2",
                         "Block-Matching and 3D filtering, using Vulkan compute",
                         VS_MAKE_VERSION(BM3DVK_VERSION_MAJOR, BM3DVK_VERSION_MINOR),
                         VAPOURSYNTH_API_VERSION,
                         0,
                         plugin);

    vspapi->registerFunction("BM3D",
                             "clip:vnode:gpu;"
                             "ref:vnode:gpu:opt;"
                             "profile:data:opt;"
                             "sigma:float[]:opt;"
                             "radius:int:opt;"
                             "block_size:int:opt;"
                             "block_step:int:opt;"
                             "group_size:int:opt;"
                             "bm_range:int:opt;"
                             "bm_step:int:opt;"
                             "ps_num:int:opt;"
                             "ps_range:int:opt;"
                             "ps_step:int:opt;"
                             "th_mse:float:opt;"
                             "hard_thr:float:opt;"
                             "matrix:int:opt;",
                             "clip:vnode:gpu;",
                             filterCreate,
                             nullptr,
                             plugin);
}
