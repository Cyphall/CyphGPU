#pragma once

#include <CyphGPU/Queue.hpp>

#include <atomic>
#include <flat_map>
#include <optional>
#include <shared_mutex>

namespace cgpu
{
class Resource
{
public:
	enum class Type : uint8_t
	{
		eImage,
		eBuffer,
	};

	virtual ~Resource() = default;

	Resource(const Resource&) = delete;
	Resource(Resource&&) = delete;

	Resource& operator=(const Resource&) = delete;
	Resource& operator=(Resource&&) = delete;

	void makeImmutable();

	bool isImmutable() const;

	// --- Internal APIs ---
	// You probably don't want to touch this.

	[[nodiscard]]
	const std::flat_map<vk::Semaphore, uint64_t>& getReadSignals() const;

	[[nodiscard]]
	const std::optional<Queue::Signal>& tryGetReadWriteSignal() const;

	void addReadSignal(const Queue::Signal& signal);

	void setReadWriteSignal(const Queue::Signal& signal);

	void clearSignals();

	void lock();

	void unlock();

	[[nodiscard]]
	Type getType() const;

	[[nodiscard]]
	bool isLayoutInitialized() const;

	void setLayoutInitialized(bool init);

protected:

	explicit Resource(Type type);

private:
	Type m_type;

	std::flat_map<vk::Semaphore, uint64_t> m_read_signals{};
	std::optional<Queue::Signal> m_read_write_signal{};

	std::shared_mutex m_mutex{};

	bool m_layout_initialized{false};

	std::atomic_bool m_immutable{false};
};
}
