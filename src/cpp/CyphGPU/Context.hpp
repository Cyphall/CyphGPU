#pragma once

#include <CyphGPU/fwd.hpp>

#include <boost/optional.hpp>
#include <magic_enum/magic_enum.hpp>
#include <vulkan/vulkan.hpp>

namespace cgpu
{
using vk::operator|;
using vk::operator&;
using vk::operator^;
using vk::operator~;

class ShaderBundle;

class Context final
{
	class PrivateKey
	{};

public:
	struct Desc
	{
		/// Optional. Default: No shader bundle.
		std::vector<const ShaderBundle*> shader_bundles{};
	};

	enum class Capability : uint8_t
	{
		eCore = 1 << 0,
		eSurfaceWin32 = 1 << 1,
		eSurfaceMetal = 1 << 2,
		eSurfaceXcb = 1 << 3,
		eSurfaceWayland = 1 << 4,
	};

	using Capabilities = vk::Flags<Capability>;

	struct CapabilityDesc
	{
		std::vector<std::string> extensions;
	};

	static constexpr uint32_t VULKAN_API_VERSION = vk::ApiVersion14;

	[[nodiscard]]
	static ContextPtr create(Desc&& desc);

	explicit Context(PrivateKey, Desc&& desc);

	Context(const Context&) = delete;
	Context(Context&&) = delete;

	Context& operator=(const Context&) = delete;
	Context& operator=(Context&&) = delete;

	[[nodiscard]]
	const Desc& getDesc() const;

	[[nodiscard]]
	const vk::detail::DispatchLoaderDynamic& getDispatcher() const;

	[[nodiscard]]
	Capabilities getCapabilities() const;

	[[nodiscard]]
	bool supportsCustomCapability(const CapabilityDesc& cap_desc) const;

	[[nodiscard]]
	std::vector<std::string> getAvailableLayers() const;

private:
	friend class ContextSession;

	Desc m_desc{};

	vk::detail::DynamicLoader m_dynamic_loader{};
	vk::detail::DispatchLoaderDynamic m_dispatcher{};

	Capabilities m_capabilities{};

	[[nodiscard]]
	static boost::optional<const CapabilityDesc&> getCapabilityDesc(Capability capability);

	[[nodiscard]]
	bool supportsCapabilityDesc(const CapabilityDesc& cap_desc) const;

	void checkCapabilitySupport();
};
}

// NOLINTBEGIN(readability-identifier-naming)
template<>
struct vk::FlagTraits<cgpu::Context::Capability>
{
	static VULKAN_HPP_CONST_OR_CONSTEXPR bool isBitmask = true;
	static VULKAN_HPP_CONST_OR_CONSTEXPR cgpu::Context::Capabilities allFlags =
		cgpu::Context::Capability::eCore |
		cgpu::Context::Capability::eSurfaceWin32 |
		cgpu::Context::Capability::eSurfaceMetal |
		cgpu::Context::Capability::eSurfaceXcb |
		cgpu::Context::Capability::eSurfaceWayland;
};

template<>
struct magic_enum::customize::enum_range<cgpu::Context::Capability>
{
	static constexpr bool is_flags = true;
};

// NOLINTEND(readability-identifier-naming)
