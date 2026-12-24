#include "Swapchain.hpp"

#include <CyphGPU/ContextSession.hpp>
#include <CyphGPU/Device.hpp>
#include <CyphGPU/DeviceSession.hpp>
#include <CyphGPU/Image.hpp>
#include <CyphGPU/Queue.hpp>
#include <CyphGPU/Surface.hpp>

#include <cassert>
#include <flat_set>
#include <ranges>
#include <tracy/Tracy.hpp>
#include <vulkan/vulkan_format_traits.hpp>

cgpu::SwapchainPtr cgpu::Swapchain::create(const DeviceSessionPtr& device_session, const SurfacePtr& surface, Desc&& desc)
{
	auto swapchain = std::make_shared<Swapchain>(PrivateKey{}, device_session, surface, std::move(desc));
	swapchain->performAcquire();
	return swapchain;
}

cgpu::Swapchain::Swapchain(PrivateKey, const DeviceSessionPtr& device_session, const SurfacePtr& surface, Desc&& desc):
	m_device_session{device_session},
	m_surface{surface},
	m_desc{std::move(desc)},
	m_queue{*m_device_session->tryGetQueue(Queue::Type::eGraphics)}
{
	assert(
		m_device_session->getDevice()->getCapabilities() & Device::Capability::eSwapchain &&
		"Cannot create swapchain when device capability Swapchain is not supported."
	);

	createSwapchain();
	createAcquireFence();
	createLayoutChangeObjects();
}

cgpu::Swapchain::~Swapchain()
{
	m_device_session->getHandle().destroyCommandPool(m_layout_change_cmdpool, nullptr, m_device_session->getDispatcher());
	m_device_session->getHandle().destroyFence(m_acquire_fence, nullptr, m_device_session->getDispatcher());
	for (auto& image : m_image_data)
	{
		m_device_session->getHandle().destroySemaphore(image.semaphore, nullptr, m_device_session->getDispatcher());
	}
	m_image_data.clear();
	m_device_session->getHandle().destroySwapchainKHR(m_handle, nullptr, m_device_session->getDispatcher());
}

const cgpu::DeviceSessionPtr& cgpu::Swapchain::getDeviceSession() const
{
	return m_device_session;
}

const cgpu::SurfacePtr& cgpu::Swapchain::getSurface() const
{
	return m_surface;
}

const cgpu::Swapchain::Desc& cgpu::Swapchain::getDesc() const
{
	return m_desc;
}

const glm::uvec2& cgpu::Swapchain::getExtent() const
{
	return m_extent;
}

const uint32_t& cgpu::Swapchain::getLayers() const
{
	return m_layers;
}

uint32_t cgpu::Swapchain::getImageCount() const
{
	return static_cast<uint32_t>(m_image_data.size());
}

const vk::SwapchainKHR& cgpu::Swapchain::getHandle()
{
	return m_handle;
}

std::optional<cgpu::ImagePtr> cgpu::Swapchain::tryGetImage()
{
	if (m_status != vk::Result::eSuccess)
	{
		return std::nullopt;
	}

	return {{shared_from_this(), m_image_data[m_acquired_image].image.get()}};
}

void cgpu::Swapchain::presentImage()
{
	ZoneScoped;

	performPresent();
	performAcquire();
}

void cgpu::Swapchain::createSwapchain()
{
	std::flat_set<vk::Format> view_formats_set;
	view_formats_set.emplace(m_desc.format.format);
	view_formats_set.emplace(getLinearEquivalent(m_desc.format.format));
	if (vk::componentCount(m_desc.format.format) >= 3)
	{
		view_formats_set.emplace(getSrgbEquivalent(m_desc.format.format));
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
		vk::PhysicalDeviceSurfaceInfo2KHR,
		vk::SurfacePresentModeKHR>
		surface_info_chain;

	auto& surface_info = surface_info_chain.get<vk::PhysicalDeviceSurfaceInfo2KHR>();
	surface_info.surface = m_surface->getHandle();

	auto& present_mode = surface_info_chain.get<vk::SurfacePresentModeKHR>();
	present_mode.presentMode = m_desc.present_mode;

	vk::SurfaceCapabilities2KHR surface_caps = m_device_session->getDevice()->getHandle().getSurfaceCapabilities2KHR(
		surface_info_chain.get<vk::PhysicalDeviceSurfaceInfo2KHR>(),
		m_device_session->getDevice()->getContextSession()->getDispatcher()
	);

	uint32_t image_count{};
	if (surface_caps.surfaceCapabilities.maxImageCount > 0)
	{
		image_count = glm::clamp(
			m_desc.preferred_image_count,
			surface_caps.surfaceCapabilities.minImageCount,
			surface_caps.surfaceCapabilities.maxImageCount
		);
	}
	else
	{
		image_count = glm::max(
			m_desc.preferred_image_count,
			surface_caps.surfaceCapabilities.minImageCount
		);
	}

	m_extent = glm::clamp(
		m_desc.preferred_extent,
		std::bit_cast<glm::uvec2>(surface_caps.surfaceCapabilities.minImageExtent),
		std::bit_cast<glm::uvec2>(surface_caps.surfaceCapabilities.maxImageExtent)
	);

	m_layers = glm::min(
		m_desc.preferred_layers,
		surface_caps.surfaceCapabilities.maxImageArrayLayers
	);

	std::optional<SwapchainPtr> old_swapchain;
	if (m_desc.old_swapchain)
	{
		if (auto locked_old_swapchain = m_desc.old_swapchain->lock())
		{
			old_swapchain = locked_old_swapchain;
		}
	}

	vk::StructureChain<
		vk::SwapchainCreateInfoKHR,
		vk::ImageUsageFlags2CreateInfoKHR,
		vk::ImageFormatListCreateInfo,
		vk::SwapchainPresentModesCreateInfoKHR>
		chain;

	auto& swapchain_info = chain.get<vk::SwapchainCreateInfoKHR>();
	swapchain_info.flags = vk::SwapchainCreateFlagBitsKHR::eMutableFormat;
	swapchain_info.surface = m_surface->getHandle();
	swapchain_info.minImageCount = image_count;
	swapchain_info.imageFormat = m_desc.format.format;
	swapchain_info.imageColorSpace = m_desc.format.colorSpace;
	swapchain_info.imageExtent = std::bit_cast<vk::Extent2D>(m_extent);
	swapchain_info.imageArrayLayers = m_layers;
	swapchain_info.imageUsage = {};
	// Swapchains are not included in maintenance11 on purpose.
	// https://github.com/KhronosGroup/Vulkan-Docs/issues/2811
	swapchain_info.imageSharingMode = queue_families.size() > 1 ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive;
	swapchain_info.queueFamilyIndexCount = static_cast<uint32_t>(queue_families.size());
	swapchain_info.pQueueFamilyIndices = queue_families.data();
	swapchain_info.preTransform = surface_caps.surfaceCapabilities.currentTransform;
	swapchain_info.compositeAlpha = m_desc.alpha_mode;
	swapchain_info.presentMode = m_desc.present_mode;
	swapchain_info.clipped = vk::True;
	swapchain_info.oldSwapchain =
		old_swapchain ?
			(*old_swapchain)->getHandle() :
			nullptr;

	auto& image_usage_info = chain.get<vk::ImageUsageFlags2CreateInfoKHR>();
	image_usage_info.usage = m_desc.usages;

	auto& image_format_list_info = chain.get<vk::ImageFormatListCreateInfo>();
	image_format_list_info.viewFormatCount = static_cast<uint32_t>(view_formats.size());
	image_format_list_info.pViewFormats = view_formats.data();

	auto& present_modes_info = chain.get<vk::SwapchainPresentModesCreateInfoKHR>();
	present_modes_info.presentModeCount = 1;
	present_modes_info.pPresentModes = &m_desc.present_mode;

	m_handle = m_device_session->getHandle().createSwapchainKHR(swapchain_info, nullptr, m_device_session->getDispatcher());

	std::vector<vk::Image> images = m_device_session->getHandle().getSwapchainImagesKHR(m_handle, m_device_session->getDispatcher());
	m_image_data.reserve(images.size());
	for (auto [i, image] : std::views::enumerate(images))
	{
		std::string name = std::format("Swapchain image {}", i);
		m_device_session->getHandle().setDebugUtilsObjectNameEXT(image, name, m_device_session->getDispatcher());

		vk::SemaphoreCreateInfo semaphore_info;
		semaphore_info.flags = {};

		vk::Semaphore semaphore = m_device_session->getHandle().createSemaphore(semaphore_info, nullptr, m_device_session->getDispatcher());

		m_image_data.emplace_back(
			std::make_unique<Image>(
				Image::PrivateKey{},
				m_device_session,
				Image::Desc{
					.name = std::move(name),
					.format = swapchain_info.imageFormat,
					.extent = {std::bit_cast<glm::uvec2>(swapchain_info.imageExtent), 1},
					.usages = m_desc.usages,
					.layers = swapchain_info.imageArrayLayers,
					.additional_view_formats = m_desc.additional_view_formats,
					.existing_handle = {{
						.image = image,
					}},
				}
			),
			semaphore
		);
	}
}

void cgpu::Swapchain::createAcquireFence()
{
	vk::FenceCreateInfo info;
	info.flags = {};

	m_acquire_fence = m_device_session->getHandle().createFence(info, nullptr, m_device_session->getDispatcher());
}

void cgpu::Swapchain::createLayoutChangeObjects()
{
	{
		vk::CommandPoolCreateInfo info;
		info.flags = {};
		info.queueFamilyIndex = m_queue->getFamily();

		m_layout_change_cmdpool = m_device_session->getHandle().createCommandPool(info, nullptr, m_device_session->getDispatcher());
	}

	{
		vk::CommandBufferAllocateInfo info;
		info.commandPool = m_layout_change_cmdpool;
		info.level = vk::CommandBufferLevel::ePrimary;
		info.commandBufferCount = static_cast<uint32_t>(m_image_data.size());

		m_present_layout_change_cmd_bufs = m_device_session->getHandle().allocateCommandBuffers(info, m_device_session->getDispatcher());
	}

	for (auto [image_data, present_layout_change_cmd_buf] : std::views::zip(m_image_data, m_present_layout_change_cmd_bufs))
	{
		{
			vk::CommandBufferBeginInfo info;
			info.flags = {};
			// info.pInheritanceInfo;

			present_layout_change_cmd_buf.begin(info, m_device_session->getDispatcher());
		}

		{
			vk::ImageMemoryBarrier2 barrier;
			barrier.srcStageMask = vk::PipelineStageFlagBits2::eNone;
			barrier.srcAccessMask = vk::AccessFlagBits2::eNone;
			barrier.dstStageMask = vk::PipelineStageFlagBits2::eNone;
			barrier.dstAccessMask = vk::AccessFlagBits2::eNone;
			barrier.oldLayout = vk::ImageLayout::eGeneral;
			barrier.newLayout = vk::ImageLayout::ePresentSrcKHR;
			barrier.srcQueueFamilyIndex = vk::QueueFamilyIgnored;
			barrier.dstQueueFamilyIndex = vk::QueueFamilyIgnored;
			barrier.image = image_data.image->getHandle();
			barrier.subresourceRange.aspectMask = vk::ImageAspectFlagBits::eColor;
			barrier.subresourceRange.baseMipLevel = 0;
			barrier.subresourceRange.levelCount = vk::RemainingMipLevels;
			barrier.subresourceRange.baseArrayLayer = 0;
			barrier.subresourceRange.layerCount = vk::RemainingArrayLayers;

			vk::DependencyInfo info;
			info.dependencyFlags = {};
			info.memoryBarrierCount = 0;
			// info.pMemoryBarriers;
			info.bufferMemoryBarrierCount = 0;
			// info.pBufferMemoryBarriers;
			info.imageMemoryBarrierCount = 1;
			info.pImageMemoryBarriers = &barrier;

			present_layout_change_cmd_buf.pipelineBarrier2(info, m_device_session->getDispatcher());
		}

		{
			present_layout_change_cmd_buf.end(m_device_session->getDispatcher());
		}
	}
}

void cgpu::Swapchain::performAcquire()
{
	ZoneScoped;

	if (m_status == vk::Result::eErrorOutOfDateKHR)
	{
		return;
	}

	{
		ZoneScopedN("Acquire");

		vk::AcquireNextImageInfoKHR info;
		info.swapchain = m_handle;
		info.timeout = std::numeric_limits<uint64_t>::max();
		info.semaphore = nullptr;
		info.fence = m_acquire_fence;
		info.deviceMask = 1;

		try
		{
			std::tie(m_status, m_acquired_image) = m_device_session->getHandle().acquireNextImage2KHR(info, m_device_session->getDispatcher());
		}
		catch (const vk::OutOfDateKHRError&)
		{
			m_status = vk::Result::eErrorOutOfDateKHR;
			return;
		}
	}

	{
		ZoneScopedN("Wait acquire");
		std::ignore = m_device_session->getHandle().waitForFences(m_acquire_fence, vk::False, std::numeric_limits<uint64_t>::max(), m_device_session->getDispatcher());
		m_device_session->getHandle().resetFences(m_acquire_fence, m_device_session->getDispatcher());
	}

	m_image_data[m_acquired_image].image->clearSignals();
	m_image_data[m_acquired_image].image->setLayoutInitialized(false);
}

void cgpu::Swapchain::performPresent()
{
	ZoneScoped;

	if (m_status == vk::Result::eErrorOutOfDateKHR)
	{
		return;
	}

	auto& image_data = m_image_data[m_acquired_image];

	assert(!image_data.image->isImmutable() && "A swapchain image cannot be made immutable.");

	if (image_data.image->isLayoutInitialized())
	{
		{
			ZoneScopedN("Timeline -> Binary + layout change");

			m_queue->timelineToBinary(
				shared_from_this(),
				image_data.image->getReadSignals().keys(),
				image_data.image->getReadSignals().values(),
				m_present_layout_change_cmd_bufs[m_acquired_image],
				image_data.semaphore
			);
		}

		{
			ZoneScopedN("Present");

			m_status = m_queue->swapchainPresent(
				shared_from_this(),
				m_acquired_image,
				image_data.semaphore
			);
		}
	}
	else
	{
		vk::ReleaseSwapchainImagesInfoKHR info;
		info.swapchain = m_handle;
		info.imageIndexCount = 1;
		info.pImageIndices = &m_acquired_image;

		{
			ZoneScopedN("Release");

			m_device_session->getHandle().releaseSwapchainImagesKHR(info, m_device_session->getDispatcher());
		}
	}
}
