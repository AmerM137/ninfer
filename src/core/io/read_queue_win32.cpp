#include "core/io/read_queue.h"

#include <stdexcept>

namespace ninfer::io {

// The queue is built on io_uring with registered files and buffers, which Windows has no
// equivalent for. Construction is the single point that reports this, so a caller that selects
// a disk-backed read path gets the cause from the module that cannot provide it.
struct DirectReadQueue::Impl {};

namespace {
[[noreturn]] void unsupported() {
    throw std::runtime_error("DirectReadQueue is not supported on Windows (requires io_uring)");
}
} // namespace

DirectReadQueue::DirectReadQueue(std::span<const FileView>, std::span<const MemorySpan>,
                                 std::uint32_t) {
    unsupported();
}

DirectReadQueue::~DirectReadQueue() = default;

ReadAdmission DirectReadQueue::try_enqueue(DirectRead) { unsupported(); }

void DirectReadQueue::submit() { unsupported(); }

std::size_t DirectReadQueue::poll(std::span<ReadCompletion>) { unsupported(); }

ReadWake DirectReadQueue::wait() { unsupported(); }

void DirectReadQueue::wake() { unsupported(); }

void DirectReadQueue::close() {}

void DirectReadQueue::drain() {}

std::size_t DirectReadQueue::outstanding() const noexcept { return 0; }

} // namespace ninfer::io
