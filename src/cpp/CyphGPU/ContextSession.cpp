#include "ContextSession.hpp"

#include <CyphGPU/Device.hpp>
#include <CyphGPU/Utils.hpp>

#include <cassert>
#include <cstdlib>
#include <magic_enum/magic_enum.hpp>
#include <ranges>
#include <spdlog/spdlog.h>
#include <unordered_set>

namespace
{
VKAPI_ATTR vk::Bool32 VKAPI_CALL messageCallback(
	vk::DebugUtilsMessageSeverityFlagBitsEXT message_severity,
	vk::DebugUtilsMessageTypeFlagsEXT,
	const vk::DebugUtilsMessengerCallbackDataEXT* message_data,
	void*
)
{
	switch (message_severity)
	{
	case vk::DebugUtilsMessageSeverityFlagBitsEXT::eError:
		spdlog::error(message_data->pMessage);
		break;
	case vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning:
		spdlog::warn(message_data->pMessage);
		break;
	case vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo:
		spdlog::info(message_data->pMessage);
		break;
	case vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose:
		spdlog::debug(message_data->pMessage);
		break;
	}

	return vk::False;
}

void fillDebugInfo(vk::DebugUtilsMessengerCreateInfoEXT& debug_info)
{
	debug_info.flags = {};
	debug_info.messageSeverity =
		vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose |
		vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo |
		vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
		vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
	debug_info.messageType =
		vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
		vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
		vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance;
	debug_info.pfnUserCallback = &messageCallback;
	debug_info.pUserData = nullptr;
}
}

cgpu::ContextSessionPtr cgpu::ContextSession::create(const ContextPtr& context, Desc&& desc)
{
	return std::make_shared<ContextSession>(PrivateKey{}, context, std::move(desc));
}

cgpu::ContextSession::ContextSession(PrivateKey, const ContextPtr& context, Desc&& desc):
	m_context{context},
	m_desc{std::move(desc)},
	m_dispatcher{context->getDispatcher()}
{
	assert(
		m_context->getCapabilities() & Context::Capability::eCore &&
		"Cannot create a session for a context that does not support the Core capability."
	);

#if defined(_WIN32)
	_putenv_s("AMD_ENABLE_LLPC", "1");
#else
	setenv("AMD_ENABLE_LLPC", "1", 1);
#endif

	createInstance();
	createDebugMessenger();
	queryDevices();
}

cgpu::ContextSession::~ContextSession()
{
	m_handle.destroy(m_messenger, nullptr, m_dispatcher);
	m_handle.destroy(nullptr, m_dispatcher);
}

const cgpu::ContextPtr& cgpu::ContextSession::getContext() const
{
	return m_context;
}

const cgpu::ContextSession::Desc& cgpu::ContextSession::getDesc() const
{
	return m_desc;
}

const vk::detail::DispatchLoaderDynamic& cgpu::ContextSession::getDispatcher() const
{
	return m_dispatcher;
}

const vk::Instance& cgpu::ContextSession::getHandle()
{
	return m_handle;
}

std::vector<cgpu::DevicePtr> cgpu::ContextSession::getDevices() const
{
	std::vector<DevicePtr> devices;
	devices.reserve(m_devices.size());
	for (const auto& device : m_devices)
	{
		devices.emplace_back(shared_from_this(), device.get());
	}

	return devices;
}

void cgpu::ContextSession::createInstance()
{
	vk::ApplicationInfo app_info;
	app_info.pApplicationName = m_desc.application_name.c_str();
	app_info.applicationVersion = m_desc.application_version;
	app_info.pEngineName = "CyphGPU";
	app_info.engineVersion = 0;
	app_info.apiVersion = Context::VULKAN_API_VERSION;

	std::unordered_set<const char*, StringHash, StringEqualTo> unique_extensions;
	auto add_cap_desc = [&](const Context::CapabilityDesc& cap_desc) {
		unique_extensions.insert_range(cap_desc.extensions | std::views::transform([](const auto& ext) { return ext.c_str(); }));
	};

	for (Context::Capability cap : magic_enum::enum_values<Context::Capability>())
	{
		if (m_context->getCapabilities() & cap)
		{
			add_cap_desc(*Context::getCapabilityDesc(cap));
		}
	}

	for (const Context::CapabilityDesc& custom_cap_desc : m_desc.custom_capabilities)
	{
		assert(m_context->supportsCustomCapability(custom_cap_desc));
		add_cap_desc(custom_cap_desc);
	}

	std::vector<const char*> extensions{unique_extensions.begin(), unique_extensions.end()};

	vk::StructureChain<
		vk::InstanceCreateInfo,
		vk::DebugUtilsMessengerCreateInfoEXT>
		chain;

	auto& instance_info = chain.get<vk::InstanceCreateInfo>();
	instance_info.flags = {};
	instance_info.pApplicationInfo = &app_info;
	instance_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
	instance_info.ppEnabledExtensionNames = extensions.data();
	instance_info.enabledLayerCount = static_cast<uint32_t>(m_desc.enabled_layers.size());
	instance_info.ppEnabledLayerNames = m_desc.enabled_layers.data();

	fillDebugInfo(chain.get<vk::DebugUtilsMessengerCreateInfoEXT>());

	m_handle = vk::createInstance(chain.get(), nullptr, m_dispatcher);

	m_dispatcher.init(m_handle);
}

void cgpu::ContextSession::createDebugMessenger()
{
	vk::DebugUtilsMessengerCreateInfoEXT debug_info;
	fillDebugInfo(debug_info);

	m_messenger = m_handle.createDebugUtilsMessengerEXT(debug_info, nullptr, m_dispatcher);
}

void cgpu::ContextSession::queryDevices()
{
	for (auto physical_device : m_handle.enumeratePhysicalDevices(m_dispatcher))
	{
		m_devices.emplace_back(std::make_unique<Device>(Device::PrivateKey{}, *this, physical_device));
	}
}
