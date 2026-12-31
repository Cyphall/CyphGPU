#pragma once

#include <CyphGPU/ComputeShaderState.hpp>
#include <CyphGPU/Device.hpp>
#include <CyphGPU/FragmentOutputState.hpp>
#include <CyphGPU/FragmentShaderState.hpp>
#include <CyphGPU/fwd.hpp>
#include <CyphGPU/MemoryType.hpp>
#include <CyphGPU/PreRasterizationShaderState.hpp>
#include <CyphGPU/Queue.hpp>
#include <CyphGPU/Sampler.hpp>
#include <CyphGPU/VertexInputState.hpp>

#include <atomic>
#include <condition_variable>
#include <magic_enum/magic_enum.hpp>
#include <queue>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.hpp>

namespace cgpu
{
namespace detail
{
class ShaderChainBuilder;
}

class DeviceSession final : public std::enable_shared_from_this<DeviceSession>
{
	class PrivateKey
	{};

public:
	struct Desc
	{
		/// Optional. Default: empty.
		std::vector<Device::CapabilityDesc> custom_capabilities{};
	};

	static constexpr size_t MAX_QUEUE_COUNT = 3;

	[[nodiscard]]
	static DeviceSessionPtr create(const DevicePtr& device, Desc&& desc);

	explicit DeviceSession(PrivateKey, const DevicePtr& device, Desc&& desc);

	DeviceSession(const DeviceSession&) = delete;
	DeviceSession(DeviceSession&&) = delete;

	DeviceSession& operator=(const DeviceSession&) = delete;
	DeviceSession& operator=(DeviceSession&&) = delete;

	~DeviceSession();

	[[nodiscard]]
	const DevicePtr& getDevice() const;

	[[nodiscard]]
	const Desc& getDesc() const;

	[[nodiscard]]
	const vk::detail::DispatchLoaderDynamic& getDispatcher() const;

	[[nodiscard]]
	const vk::Device& getHandle();

	/// Graphics queue always exists.
	/// Async compute and async transfer queues may not exist.
	[[nodiscard]]
	std::optional<QueuePtr> tryGetQueue(Queue::Type type) const;

	/// Helper that returns the desired queue if present, or the graphics queue otherwise.
	[[nodiscard]]
	QueuePtr getBestQueue(Queue::Type type) const;

	/// Must be called when trying to destroy this DeviceSession due to
	/// unavoidable device->queue->payload_objects->device cyclic dependencies.
	void waitIdle();

private:
	friend class Buffer;
	friend class Image;
	friend class Sampler;
	friend class Swapchain;
	friend class VertexInputState;
	friend class PreRasterizationShaderState;
	friend class FragmentShaderState;
	friend class FragmentOutputState;
	friend class ComputeShaderState;
	friend class CommandRecorder;
	friend class GraphicsPassContext;
	friend class detail::ShaderChainBuilder;

	struct MemoryPool
	{
		VmaPool handle{};
		bool is_host_visible{};
	};

	struct Heap
	{
		vk::Buffer buffer{};
		VmaAllocation alloc{};
		std::byte* host_ptr{};
		vk::DeviceSize descriptor_size{};
		vk::BindHeapInfoEXT bind_heap_info{};
		std::vector<uint32_t> available_indices{};
		std::shared_mutex mutex{};

		[[nodiscard]]
		std::pair<uint32_t, vk::HostAddressRangeEXT> reserveIndex();

		void releaseIndex(uint32_t index);
	};

	template<class T>
	class MetaObjectRegistry
	{
	public:
		[[nodiscard]]
		T& get(DeviceSession& device_session, T::Desc&& desc);

		void clear();

	private:
		std::unordered_map<typename T::Desc, std::unique_ptr<T>> m_map{};
		std::shared_mutex m_mutex{};
	};

	struct GraphicsPipelineKey
	{
		VertexInputState* vertex_input_state{};
		PreRasterizationShaderState* pre_rasterization_shader_state{};
		FragmentShaderState* fragment_shader_state{};
		FragmentOutputState* fragment_output_state{};

		bool operator==(const GraphicsPipelineKey&) const = default;
	};

	struct GraphicsPipelineKeyHasher
	{
		std::size_t operator()(const GraphicsPipelineKey& key) const noexcept;
	};

	struct GraphicsPipelineValue
	{
		vk::Pipeline fast_link_pipeline{};
		std::atomic<vk::Pipeline> opt_pipeline{}; // Nullable

		[[nodiscard]]
		vk::Pipeline getBestPipeline() const;
	};

	DevicePtr m_device;

	Desc m_desc;

	vk::detail::DispatchLoaderDynamic m_dispatcher;

	vk::Device m_handle{};

	std::vector<uint32_t> m_active_queue_families{};

	mutable std::array<std::optional<Queue>, magic_enum::enum_count<Queue::Type>()> m_queues{};

	VmaAllocator m_allocator{};

	std::array<MemoryPool, magic_enum::enum_count<MemoryType>()> m_memory_pools{};

	Heap m_sampler_heap{};
	Heap m_resource_heap{};

	MetaObjectRegistry<Sampler> m_sampler_registry{};
	MetaObjectRegistry<VertexInputState> m_vertex_input_state_registry{};
	MetaObjectRegistry<PreRasterizationShaderState> m_pre_rasterization_shader_state_registry{};
	MetaObjectRegistry<FragmentShaderState> m_fragment_shader_state_registry{};
	MetaObjectRegistry<FragmentOutputState> m_fragment_output_state_registry{};
	MetaObjectRegistry<ComputeShaderState> m_compute_shader_state_registry{};

	std::unordered_map<
		GraphicsPipelineKey,
		std::unique_ptr<GraphicsPipelineValue>,
		GraphicsPipelineKeyHasher>
		m_graphics_pipeline_registry{};
	std::shared_mutex m_graphics_pipeline_registry_mutex{};

	std::shared_mutex m_graphics_pipeline_opt_mutex{};
	std::condition_variable_any m_graphics_pipeline_opt_cv{};
	std::queue<std::pair<GraphicsPipelineKey, std::atomic<vk::Pipeline>*>> m_graphics_pipeline_opt_queue{};
	std::jthread m_graphics_pipeline_opt_thread{};

#if defined(TRACY_ENABLE)
	std::jthread m_tracy_collect_thread{};
#endif

	void createDevice();
	void createAllocator();
	void createMemoryPools();
	void createDescriptorHeaps();
	void createGraphicsPipelineOptThread();
#if defined(TRACY_ENABLE)
	void createTracyCollectThread();
#endif

	[[nodiscard]]
	const VmaAllocator& getAllocator() const;

	[[nodiscard]]
	const MemoryPool& getMemoryPool(MemoryType type) const;

	[[nodiscard]]
	std::span<const uint32_t> getActiveQueueFamilies() const;

	[[nodiscard]]
	uint32_t createResourceDescriptor(const vk::ResourceDescriptorInfoEXT& info);

	[[nodiscard]]
	uint32_t createSamplerDescriptor(const vk::SamplerCreateInfo& info);

	void deleteResourceDescriptor(uint32_t index);

	void deleteSamplerDescriptor(uint32_t index);

	[[nodiscard]]
	const vk::BindHeapInfoEXT& getResourceBindHeapInfo() const;

	[[nodiscard]]
	const vk::BindHeapInfoEXT& getSamplerBindHeapInfo() const;

	[[nodiscard]]
	Sampler& getSampler(Sampler::Desc&& desc);

	[[nodiscard]]
	VertexInputState& getVertexInputState(VertexInputState::Desc&& desc);

	[[nodiscard]]
	PreRasterizationShaderState& getPreRasterizationShaderState(PreRasterizationShaderState::Desc&& desc);

	[[nodiscard]]
	FragmentShaderState& getFragmentShaderState(FragmentShaderState::Desc&& desc);

	[[nodiscard]]
	FragmentOutputState& getFragmentOutputState(FragmentOutputState::Desc&& desc);

	[[nodiscard]]
	ComputeShaderState& getComputeShaderState(ComputeShaderState::Desc&& desc);

	[[nodiscard]]
	vk::Pipeline linkGraphicsPipeline(const GraphicsPipelineKey& key, bool lto);

	[[nodiscard]]
	vk::Pipeline getGraphicsPipeline(
		const VertexInputStatePtr& vertex_input_state,
		const PreRasterizationShaderStatePtr& pre_rasterization_shader_state,
		const FragmentShaderStatePtr& fragment_shader_state,
		const FragmentOutputStatePtr& fragment_output_state
	);
};
}
