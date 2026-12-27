#pragma once

#include <CyphGPU/fwd.hpp>
#include <CyphGPU/MemoryType.hpp>
#include <CyphGPU/Resource.hpp>
#include <CyphGPU/ShaderTypes.hpp>
#include <CyphGPU/Utils.hpp>

#include <atomic>
#include <flat_map>
#include <glm/glm.hpp>
#include <optional>
#include <shared_mutex>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.hpp>

namespace cgpu
{
class Image final : public Resource
{
	class PrivateKey
	{};

public:
	struct Desc
	{
		struct ExistingHandle
		{
			/// Required.
			vk::Image image CGPU_REQUIRED;
			/// Optional. Default: false.
			///
			/// true if the image is already in the GENERAL layout.
			bool layout_initialized{false};
		};

		/// Required.
		std::string name CGPU_REQUIRED;
		/// Required.
		vk::Format format CGPU_REQUIRED;
		/// Required.
		glm::uvec3 extent CGPU_REQUIRED;
		/// Required.
		vk::ImageUsageFlags2KHR usages CGPU_REQUIRED;
		/// Optional. Default: 2D.
		vk::ImageType type{vk::ImageType::e2D};
		/// Optional. Default: GPU high-prio.
		MemoryType memory_type{MemoryType::eGPUHighPrio};
		/// Optional. Default: 1.
		uint32_t levels{1};
		/// Optional. Default: 1.
		uint32_t layers{1};
		/// Optional. Default: 1.
		vk::SampleCountFlagBits samples{vk::SampleCountFlagBits::e1};
		/// Optional. Default: No additional view format.
		std::vector<vk::Format> additional_view_formats{};
		/// Optional. Default: false.
		///
		/// For 2D images, must have extent.x == extent.y, layers >= 6 and samples == 1.
		bool allow_cube_view{false};
		/// Optional. Default: false.
		///
		/// For 3D images.
		bool allow_2d_array_view{false};
		/// Optional. Default: false.
		///
		/// For compressed images.
		bool allow_block_texel_view{false};
		/// Optional. Default: No existing handle.
		///
		/// Other desc parameters must still match what the image was created with.
		std::optional<ExistingHandle> existing_handle{};
	};

	struct SampledDescriptorOverrides
	{
		/// Default: Same as image type.
		std::optional<vk::ImageViewType> type{};
		/// Default: Image format.
		std::optional<vk::Format> format{};
		/// Default: All levels.
		std::optional<Range<uint32_t>> levels{};
		/// Default: First layer = 0. Layer count = 6 if type is Cube, all layers if type is *Array, 1 otherwise.
		std::optional<Range<uint32_t>> layers{};
		/// Default: Main aspect. For depth-stencil formats, the default aspect is depth.
		std::optional<vk::ImageAspectFlagBits> aspect{};
		/// Default: Identity.
		std::optional<vk::ComponentMapping> swizzle{};
	};

	struct StorageDescriptorOverrides
	{
		/// Default: Same as image type.
		std::optional<vk::ImageViewType> type{};
		/// Default: Image format.
		///
		/// Storage descriptors do not support sRGB formats.
		/// If the format is an sRGB format, the equivalent linear format will be used instead.
		std::optional<vk::Format> format{};
		/// Default: 0.
		std::optional<uint32_t> level{};
		/// Default: First layer = 0. Layer count = 6 if type is Cube, all layers if type is *Array, 1 otherwise.
		std::optional<Range<uint32_t>> layers{};
		/// Default: Main aspect. For depth-stencil formats, the default aspect is depth.
		std::optional<vk::ImageAspectFlagBits> aspect{};
	};

	[[nodiscard]]
	static ImagePtr create(const DeviceSessionPtr& device_session, Desc&& desc);

	/// Used when the image lifetime is tied to another object (e.g. a swapchain).
	///
	/// DO NOT USE DIRECTLY.
	[[nodiscard]]
	static std::unique_ptr<Image> createUnique(const DeviceSessionPtr& device_session, Desc&& desc);

	explicit Image(PrivateKey, const DeviceSessionPtr& device_session, Desc&& desc);

	Image(const Image&) = delete;
	Image(Image&&) = delete;

	Image& operator=(const Image&) = delete;
	Image& operator=(Image&&) = delete;

	~Image() override;

	[[nodiscard]]
	const DeviceSessionPtr& getDeviceSession() const;

	[[nodiscard]]
	const Desc& getDesc() const;

	[[nodiscard]]
	const vk::Image& getHandle();

	[[nodiscard]]
	SampledImageHandle getSampledDescriptorIndirect();

	[[nodiscard]]
	SampledImageHandle getSampledDescriptorIndirect(const SampledDescriptorOverrides& overrides);

	[[nodiscard]]
	StorageImageHandle getStorageDescriptorIndirect();

	[[nodiscard]]
	StorageImageHandle getStorageDescriptorIndirect(const StorageDescriptorOverrides& overrides);

	[[nodiscard]]
	glm::uvec3 calcLevelExtent(uint32_t level) const;

	[[nodiscard]]
	vk::DeviceSize calcByteSize(Range<uint32_t> levels, uint32_t layers, std::optional<vk::ImageAspectFlags> aspects = std::nullopt) const;

private:
	friend class CommandRecorder;
	friend class Swapchain;

	struct SampledDescriptorInfo
	{
		vk::ImageViewType type{};
		vk::Format format{};
		Range<uint32_t> levels{};
		Range<uint32_t> layers{};
		vk::ImageAspectFlagBits aspect{};
		vk::ComponentMapping swizzle{};

		auto operator<=>(const SampledDescriptorInfo&) const = default;
	};

	struct StorageDescriptorInfo
	{
		vk::ImageViewType type{};
		vk::Format format{};
		uint32_t level{};
		Range<uint32_t> layers{};
		vk::ImageAspectFlagBits aspect{};

		auto operator<=>(const StorageDescriptorInfo&) const = default;
	};

	struct AttachmentViewInfo
	{
		vk::Format format{};
		uint32_t level{};
		Range<uint32_t> layers{};
		vk::ImageAspectFlags aspects{};
		vk::ImageUsageFlagBits2KHR usage{};

		auto operator<=>(const AttachmentViewInfo&) const = default;
	};

	static constexpr uint32_t INVALID_DESCRIPTOR_IDX = ~0u;

	DeviceSessionPtr m_device_session;

	Desc m_desc;

	vk::Image m_handle{};
	std::optional<VmaAllocation> m_alloc{};

	vk::ImageViewType m_default_view_type{};
	vk::ImageAspectFlagBits m_default_view_aspect{};
	vk::Format m_default_view_linear_format{};

	std::vector<std::pair<SampledDescriptorInfo, uint32_t>> m_sampled_registry;
	std::vector<std::pair<StorageDescriptorInfo, uint32_t>> m_storage_registry;

	std::atomic_uint m_default_sampled_descriptor_idx{INVALID_DESCRIPTOR_IDX};
	std::atomic_uint m_default_storage_descriptor_idx{INVALID_DESCRIPTOR_IDX};

	std::shared_mutex m_registry_mutex{};

	//TODO: remove once we have an extension to remove image views from attachments
	std::vector<std::pair<AttachmentViewInfo, vk::ImageView>> m_attachment_registry;

	void createImage();

	uint32_t calcDefaultLayerCount(vk::ImageViewType type);

	[[nodiscard]]
	vk::ImageView getAttachmentView(vk::Format format, uint32_t level, Range<uint32_t> layers, vk::ImageAspectFlags aspects, vk::ImageUsageFlagBits2KHR usage);
};
}
