#include "Context.hpp"

#include <CyphGPU/ShaderBundle.hpp>
#include <CyphGPU/Utils.hpp>

#include <magic_enum/magic_enum.hpp>
#include <unordered_set>
#include <utility>

#if defined(CYPHGPU_ENABLE_IMGUI_BACKEND)
CGPU_DECLARE_SHADER_BUNDLE(ImGui_shader)
#endif

cgpu::ContextPtr cgpu::Context::create(Desc&& desc)
{
	return std::make_shared<Context>(PrivateKey{}, std::move(desc));
}

cgpu::Context::Context(PrivateKey, Desc&& desc):
	m_desc{std::move(desc)}
{
#if defined(CYPHGPU_ENABLE_IMGUI_BACKEND)
	m_desc.shader_bundles.emplace_back(&ImGui_shader);
#endif

	if (!m_dynamic_loader.success())
	{
		throw std::runtime_error("Failed to load Vulkan loader.");
	}

	m_dispatcher.init(m_dynamic_loader);

	checkCapabilitySupport();
}

const cgpu::Context::Desc& cgpu::Context::getDesc() const
{
	return m_desc;
}

const vk::detail::DispatchLoaderDynamic& cgpu::Context::getDispatcher() const
{
	return m_dispatcher;
}

cgpu::Context::Capabilities cgpu::Context::getCapabilities() const
{
	return m_capabilities;
}

bool cgpu::Context::supportsCustomCapability(const CapabilityDesc& cap_desc) const
{
	// If core is not supported, nothing is considered supported
	if (!(m_capabilities & Capability::eCore))
	{
		return false;
	}

	return supportsCapabilityDesc(cap_desc);
}

std::vector<std::string> cgpu::Context::getAvailableLayers() const
{
	std::vector<std::string> available_layers;
	for (const vk::LayerProperties& layer_properties : vk::enumerateInstanceLayerProperties(m_dispatcher))
	{
		available_layers.emplace_back(layer_properties.layerName.data());
	}
	return available_layers;
}

boost::optional<const cgpu::Context::CapabilityDesc&> cgpu::Context::getCapabilityDesc(Capability capability)
{
	static const CapabilityDesc CORE{
		{
			vk::EXTDebugUtilsExtensionName,
		}
	};

#if defined(VK_USE_PLATFORM_WIN32_KHR)
	static const CapabilityDesc SURFACE_WIN32{
		{
			vk::KHRSurfaceExtensionName,
			vk::KHRSurfaceMaintenance1ExtensionName,
			vk::KHRGetSurfaceCapabilities2ExtensionName,
			vk::EXTSwapchainColorSpaceExtensionName,
			vk::KHRWin32SurfaceExtensionName,
		}
	};
#endif

#if defined(VK_USE_PLATFORM_METAL_EXT)
	static const CapabilityDesc SURFACE_METAL{
		{
			vk::KHRSurfaceExtensionName,
			vk::KHRSurfaceMaintenance1ExtensionName,
			vk::KHRGetSurfaceCapabilities2ExtensionName,
			vk::EXTSwapchainColorSpaceExtensionName,
			vk::EXTMetalSurfaceExtensionName,
		}
	};
#endif

#if defined(VK_USE_PLATFORM_XCB_KHR)
	static const CapabilityDesc SURFACE_XCB{
		{
			vk::KHRSurfaceExtensionName,
			vk::KHRSurfaceMaintenance1ExtensionName,
			vk::KHRGetSurfaceCapabilities2ExtensionName,
			vk::EXTSwapchainColorSpaceExtensionName,
			vk::KHRXcbSurfaceExtensionName,
		}
	};
#endif

#if defined(VK_USE_PLATFORM_WAYLAND_KHR)
	static const CapabilityDesc SURFACE_WAYLAND{
		{
			vk::KHRSurfaceExtensionName,
			vk::KHRSurfaceMaintenance1ExtensionName,
			vk::KHRGetSurfaceCapabilities2ExtensionName,
			vk::EXTSwapchainColorSpaceExtensionName,
			vk::KHRWaylandSurfaceExtensionName,
		}
	};
#endif

	switch (capability)
	{
	case Capability::eCore: return CORE;
#if defined(VK_USE_PLATFORM_WIN32_KHR)
	case Capability::eSurfaceWin32: return SURFACE_WIN32;
#else
	case Capability::eSurfaceWin32: return boost::none;
#endif
#if defined(VK_USE_PLATFORM_METAL_EXT)
	case Capability::eSurfaceMetal: return SURFACE_METAL;
#else
	case Capability::eSurfaceMetal: return boost::none;
#endif
#if defined(VK_USE_PLATFORM_XCB_KHR)
	case Capability::eSurfaceXcb: return SURFACE_XCB;
#else
	case Capability::eSurfaceXcb: return boost::none;
#endif
#if defined(VK_USE_PLATFORM_WAYLAND_KHR)
	case Capability::eSurfaceWayland: return SURFACE_WAYLAND;
#else
	case Capability::eSurfaceWayland: return boost::none;
#endif
	default: std::unreachable();
	}
}

bool cgpu::Context::supportsCapabilityDesc(const CapabilityDesc& cap_desc) const
{
	std::unordered_set<std::string, StringHash, StringEqualTo> supported_extensions;
	for (const vk::ExtensionProperties& extension_properties : vk::enumerateInstanceExtensionProperties(nullptr, m_dispatcher))
	{
		supported_extensions.emplace(extension_properties.extensionName.data());
	}

	for (const char* required_extension : cap_desc.extensions)
	{
		if (!supported_extensions.contains(required_extension))
		{
			return false;
		}
	}

	return true;
}

void cgpu::Context::checkCapabilitySupport()
{
	// If the Vulkan version is not supported, nothing is considered supported
	uint32_t api_version = vk::enumerateInstanceVersion(m_dispatcher);
	if (api_version < VULKAN_API_VERSION)
	{
		return;
	}

	for (Capability capability : magic_enum::enum_values<Capability>())
	{
		boost::optional<const CapabilityDesc&> cap_desc = getCapabilityDesc(capability);
		if (cap_desc && supportsCapabilityDesc(*cap_desc))
		{
			m_capabilities |= capability;
		}
	}

	// If core is not supported, nothing is considered supported
	if (!(m_capabilities & Capability::eCore))
	{
		m_capabilities = {};
	}
}
