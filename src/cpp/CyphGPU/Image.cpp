#include "Image.hpp"

#include <CyphGPU/DeviceSession.hpp>

#include <bit>
#include <flat_set>
#include <ranges>
#include <vulkan/vulkan_format_traits.hpp>

cgpu::ImagePtr cgpu::Image::create(const DeviceSessionPtr& device_session, Desc&& desc)
{
	return std::make_shared<Image>(PrivateKey{}, device_session, std::move(desc));
}

std::unique_ptr<cgpu::Image> cgpu::Image::createUnique(const DeviceSessionPtr& device_session, Desc&& desc)
{
	return std::make_unique<Image>(PrivateKey{}, device_session, std::move(desc));
}

cgpu::Image::Image(PrivateKey, const DeviceSessionPtr& device_session, Desc&& desc):
	Resource{Type::eImage},
	m_device_session{device_session},
	m_desc{std::move(desc)}
{
	createImage();
}

cgpu::Image::~Image()
{
	for (vk::ImageView view : m_attachment_registry | std::views::values)
	{
		m_device_session->getHandle().destroyImageView(view, nullptr, m_device_session->getDispatcher());
	}
	for (uint32_t index : m_storage_registry | std::views::values)
	{
		m_device_session->deleteResourceDescriptor(index);
	}
	for (uint32_t index : m_sampled_registry | std::views::values)
	{
		m_device_session->deleteResourceDescriptor(index);
	}

	if (m_alloc)
	{
		vmaDestroyImage(m_device_session->getAllocator(), m_handle, *m_alloc);
	}
}

const cgpu::DeviceSessionPtr& cgpu::Image::getDeviceSession() const
{
	return m_device_session;
}

const cgpu::Image::Desc& cgpu::Image::getDesc() const
{
	return m_desc;
}

const vk::Image& cgpu::Image::getHandle()
{
	return m_handle;
}

cgpu::SampledImageHandle cgpu::Image::getSampledDescriptorIndirect()
{
	uint32_t idx = m_default_sampled_descriptor_idx.load(std::memory_order_acquire);
	if (idx == INVALID_DESCRIPTOR_IDX) [[unlikely]]
	{
		idx = getSampledDescriptorIndirect({}).index;
		m_default_sampled_descriptor_idx.store(idx, std::memory_order_release);
	}
	return idx;
}

cgpu::SampledImageHandle cgpu::Image::getSampledDescriptorIndirect(const SampledDescriptorOverrides& overrides)
{
	SampledDescriptorInfo info;
	info.type = overrides.type ? *overrides.type : m_default_view_type;
	info.format = overrides.format ? *overrides.format : m_desc.format;
	info.levels = overrides.levels ? *overrides.levels : Range<uint32_t>{0, m_desc.levels};
	info.layers = overrides.layers ? *overrides.layers : Range<uint32_t>{0, calcDefaultLayerCount(info.type)};
	info.aspect = overrides.aspect ? *overrides.aspect : m_default_view_aspect;
	info.swizzle = overrides.swizzle ? *overrides.swizzle : vk::ComponentMapping{};

	std::unique_lock lock{m_registry_mutex};

	auto it = std::ranges::find(m_sampled_registry, info, &std::pair<SampledDescriptorInfo, uint32_t>::first);
	if (it == m_sampled_registry.end()) [[unlikely]]
	{
		vk::StructureChain<
			vk::ImageViewCreateInfo,
			vk::ImageViewUsage2CreateInfoKHR>
			chain;

		auto& view_info = chain.get<vk::ImageViewCreateInfo>();
		view_info.flags = {};
		view_info.image = m_handle;
		view_info.viewType = info.type;
		view_info.format = info.format;
		view_info.components = info.swizzle;
		view_info.subresourceRange.aspectMask = info.aspect;
		view_info.subresourceRange.baseMipLevel = info.levels.offset;
		view_info.subresourceRange.levelCount = info.levels.size;
		view_info.subresourceRange.baseArrayLayer = info.layers.offset;
		view_info.subresourceRange.layerCount = info.layers.size;

		auto& view_usage_info = chain.get<vk::ImageViewUsage2CreateInfoKHR>();
		view_usage_info.usage = vk::ImageUsageFlagBits2KHR::eSampled;

		vk::ImageDescriptorInfoEXT typed_info;
		typed_info.pView = &chain.get();
		typed_info.layout = vk::ImageLayout::eGeneral;

		vk::ResourceDescriptorInfoEXT desc_info;
		desc_info.type = vk::DescriptorType::eSampledImage;
		desc_info.data.pImage = &typed_info;

		m_sampled_registry.emplace_back(info, m_device_session->createResourceDescriptor(desc_info));
		it = m_sampled_registry.end() - 1;
	}

	return it->second;
}

cgpu::StorageImageHandle cgpu::Image::getStorageDescriptorIndirect()
{
	uint32_t idx = m_default_storage_descriptor_idx.load(std::memory_order_acquire);
	if (idx == INVALID_DESCRIPTOR_IDX) [[unlikely]]
	{
		idx = getStorageDescriptorIndirect({}).index;
		m_default_storage_descriptor_idx.store(idx, std::memory_order_release);
	}
	return idx;
}

cgpu::StorageImageHandle cgpu::Image::getStorageDescriptorIndirect(const StorageDescriptorOverrides& overrides)
{
	StorageDescriptorInfo info;
	info.type = overrides.type ? *overrides.type : m_default_view_type;
	info.format = overrides.format ? getLinearEquivalent(*overrides.format) : m_default_view_linear_format;
	info.level = overrides.level ? *overrides.level : 0;
	info.layers = overrides.layers ? *overrides.layers : Range<uint32_t>{0, calcDefaultLayerCount(info.type)};
	info.aspect = overrides.aspect ? *overrides.aspect : m_default_view_aspect;

	std::unique_lock lock{m_registry_mutex};

	auto it = std::ranges::find(m_storage_registry, info, &std::pair<StorageDescriptorInfo, uint32_t>::first);
	if (it == m_storage_registry.end()) [[unlikely]]
	{
		vk::StructureChain<
			vk::ImageViewCreateInfo,
			vk::ImageViewUsage2CreateInfoKHR>
			chain;

		auto& view_info = chain.get<vk::ImageViewCreateInfo>();
		view_info.flags = {};
		view_info.image = m_handle;
		view_info.viewType = info.type;
		view_info.format = info.format;
		view_info.components = vk::ComponentMapping{};
		view_info.subresourceRange.aspectMask = info.aspect;
		view_info.subresourceRange.baseMipLevel = info.level;
		view_info.subresourceRange.levelCount = 1;
		view_info.subresourceRange.baseArrayLayer = info.layers.offset;
		view_info.subresourceRange.layerCount = info.layers.size;

		auto& view_usage_info = chain.get<vk::ImageViewUsage2CreateInfoKHR>();
		view_usage_info.usage = vk::ImageUsageFlagBits2KHR::eStorage;

		vk::ImageDescriptorInfoEXT typed_info;
		typed_info.pView = &chain.get();
		typed_info.layout = vk::ImageLayout::eGeneral;

		vk::ResourceDescriptorInfoEXT desc_info;
		desc_info.type = vk::DescriptorType::eStorageImage;
		desc_info.data.pImage = &typed_info;

		m_storage_registry.emplace_back(info, m_device_session->createResourceDescriptor(desc_info));
		it = m_storage_registry.end() - 1;
	}

	return it->second;
}

glm::uvec3 cgpu::Image::calcLevelExtent(uint32_t level) const
{
	return calcImageLevelExtent(m_desc.extent, level);
}

vk::DeviceSize cgpu::Image::calcByteSize(Range<uint32_t> levels, uint32_t layers, std::optional<vk::ImageAspectFlags> aspects) const
{
	return calcImageByteSize(m_desc.format, m_desc.extent, levels, layers, aspects);
}

void cgpu::Image::createImage()
{
	if (m_desc.existing_handle)
	{
		m_handle = m_desc.existing_handle->image;
		setLayoutInitialized(m_desc.existing_handle->layout_initialized);
	}
	else
	{
		vk::ImageCreateFlags flags;
		flags |= vk::ImageCreateFlagBits::eMutableFormat;
		flags |= vk::ImageCreateFlagBits::eExtendedUsage;
		if (m_desc.allow_cube_view)
		{
			flags |= vk::ImageCreateFlagBits::eCubeCompatible;
		}
		if (m_desc.allow_2d_array_view)
		{
			flags |= vk::ImageCreateFlagBits::e2DArrayCompatible;
		}
		if (m_desc.allow_block_texel_view)
		{
			flags |= vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
		}

		std::flat_set<vk::Format> view_formats_set;
		view_formats_set.emplace(m_desc.format);
		view_formats_set.emplace(getLinearEquivalent(m_desc.format));
		if (vk::componentCount(m_desc.format) >= 3)
		{
			view_formats_set.emplace(getSrgbEquivalent(m_desc.format));
		}
		for (vk::Format format : m_desc.additional_view_formats)
		{
			view_formats_set.emplace(format);
			view_formats_set.emplace(getLinearEquivalent(format));
			if (vk::componentCount(format) >= 3)
			{
				view_formats_set.emplace(getSrgbEquivalent(format));
			}
		}

		std::vector<vk::Format> view_formats = std::move(view_formats_set).extract();

		std::span<const uint32_t> queue_families = m_device_session->getActiveQueueFamilies();

		vk::StructureChain<
			vk::ImageCreateInfo,
			vk::ImageUsageFlags2CreateInfoKHR,
			vk::ImageFormatListCreateInfo>
			chain;

		auto& image_info = chain.get<vk::ImageCreateInfo>();
		image_info.flags = flags;
		image_info.imageType = m_desc.type;
		image_info.format = m_desc.format;
		image_info.extent.width = m_desc.extent.x;
		image_info.extent.height = m_desc.extent.y;
		image_info.extent.depth = m_desc.extent.z;
		image_info.mipLevels = m_desc.levels;
		image_info.arrayLayers = m_desc.layers;
		image_info.samples = m_desc.samples;
		image_info.tiling = vk::ImageTiling::eOptimal;
		image_info.usage = {};
		image_info.sharingMode = vk::SharingMode::eConcurrent;
		image_info.queueFamilyIndexCount = static_cast<uint32_t>(queue_families.size());
		image_info.pQueueFamilyIndices = queue_families.data();
		image_info.initialLayout = vk::ImageLayout::eUndefined;

		auto& image_usage_info = chain.get<vk::ImageUsageFlags2CreateInfoKHR>();
		image_usage_info.usage = m_desc.usages;

		auto& image_format_list_info = chain.get<vk::ImageFormatListCreateInfo>();
		image_format_list_info.viewFormatCount = static_cast<uint32_t>(view_formats.size());
		image_format_list_info.pViewFormats = view_formats.data();

		VmaAllocationCreateInfo alloc_create_info;
		alloc_create_info.flags = {};
		alloc_create_info.usage = VMA_MEMORY_USAGE_UNKNOWN;
		alloc_create_info.requiredFlags = {};
		alloc_create_info.preferredFlags = {};
		alloc_create_info.memoryTypeBits = {};
		alloc_create_info.pool = m_device_session->getMemoryPool(m_desc.memory_type).handle;
		alloc_create_info.pUserData = nullptr;
		alloc_create_info.priority = 0.0f;
		alloc_create_info.minAlignment = 0;

		VmaAllocationInfo alloc_info{};
		vk::detail::resultCheck(
			static_cast<vk::Result>(
				vmaCreateImage(
					m_device_session->getAllocator(),
					image_info,
					&alloc_create_info,
					reinterpret_cast<VkImage*>(&m_handle),
					&m_alloc.emplace(),
					&alloc_info
				)
			),
			"vmaCreateImage"
		);

		m_device_session->getHandle().setDebugUtilsObjectNameEXT(m_handle, m_desc.name, m_device_session->getDispatcher());
	}

	switch (m_desc.type)
	{
	case vk::ImageType::e1D: m_default_view_type = vk::ImageViewType::e1D; break;
	case vk::ImageType::e2D: m_default_view_type = vk::ImageViewType::e2D; break;
	case vk::ImageType::e3D: m_default_view_type = vk::ImageViewType::e3D; break;
	}

	vk::ImageAspectFlags aspects = getAspects(m_desc.format);
	m_default_view_aspect =
		std::has_single_bit(static_cast<vk::ImageAspectFlags::MaskType>(aspects)) ?
			std::bit_cast<vk::ImageAspectFlagBits>(aspects) :
			vk::ImageAspectFlagBits::eDepth;

	m_default_view_linear_format = getLinearEquivalent(m_desc.format);
}

uint32_t cgpu::Image::calcDefaultLayerCount(vk::ImageViewType type)
{
	if (type == vk::ImageViewType::eCube)
	{
		return 6;
	}
	if (type == vk::ImageViewType::e1DArray || type == vk::ImageViewType::e2DArray || type == vk::ImageViewType::eCubeArray)
	{
		return m_desc.layers;
	}
	return 1;
}

vk::ImageView cgpu::Image::getAttachmentView(vk::Format format, uint32_t level, Range<uint32_t> layers, vk::ImageAspectFlags aspects, vk::ImageUsageFlagBits2KHR usage)
{
	AttachmentViewInfo info;
	info.format = format;
	info.level = level;
	info.layers = layers;
	info.aspects = aspects;
	info.usage = usage;

	std::unique_lock lock{m_registry_mutex};

	auto it = std::ranges::find(m_attachment_registry, info, &std::pair<AttachmentViewInfo, vk::ImageView>::first);
	if (it == m_attachment_registry.end()) [[unlikely]]
	{
		vk::StructureChain<
			vk::ImageViewCreateInfo,
			vk::ImageViewUsage2CreateInfoKHR>
			chain;

		auto& view_info = chain.get<vk::ImageViewCreateInfo>();
		view_info.flags = {};
		view_info.image = m_handle;
		view_info.viewType = info.layers.size > 1 ? vk::ImageViewType::e2DArray : vk::ImageViewType::e2D;
		view_info.format = info.format;
		view_info.components = vk::ComponentMapping{};
		view_info.subresourceRange.aspectMask = info.aspects;
		view_info.subresourceRange.baseMipLevel = info.level;
		view_info.subresourceRange.levelCount = 1;
		view_info.subresourceRange.baseArrayLayer = info.layers.offset;
		view_info.subresourceRange.layerCount = info.layers.size;

		auto& view_usage_info = chain.get<vk::ImageViewUsage2CreateInfoKHR>();
		view_usage_info.usage = usage;

		m_attachment_registry.emplace_back(info, m_device_session->getHandle().createImageView(chain.get(), nullptr, m_device_session->getDispatcher()));
		it = m_attachment_registry.end() - 1;
	}

	return it->second;
}
