#include "core/cpu/system.h"

#include <windows.h>

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace ninfer {
namespace {

// OS CPU IDs follow hwloc's Windows numbering: processor group * 64 + bit.
constexpr std::uint32_t kGroupWidth = 64;

std::uint32_t cpu_id(WORD group, unsigned bit) { return group * kGroupWidth + bit; }

[[noreturn]] void fail(const char* operation) {
    throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                            operation);
}

GROUP_AFFINITY thread_affinity() {
    GROUP_AFFINITY affinity{};
    if (!::GetThreadGroupAffinity(::GetCurrentThread(), &affinity)) fail("read CPU affinity");
    return affinity;
}

CpuAffinity cpu_list(const GROUP_AFFINITY& affinity) {
    CpuAffinity result;
    for (unsigned bit = 0; bit < kGroupWidth; ++bit)
        if (affinity.Mask & (KAFFINITY{1} << bit)) result.push_back(cpu_id(affinity.Group, bit));
    return result;
}

std::vector<std::byte> processor_relations() {
    DWORD bytes = 0;
    if (::GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes) ||
        ::GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        fail("discover CPU topology");
    std::vector<std::byte> buffer(bytes);
    if (!::GetLogicalProcessorInformationEx(
            RelationAll,
            reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data()), &bytes))
        fail("discover CPU topology");
    buffer.resize(bytes);
    return buffer;
}

template <class Visit> void for_each_relation(const std::vector<std::byte>& buffer, Visit visit) {
    for (std::size_t offset = 0; offset < buffer.size();) {
        const auto& relation =
            *reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
        visit(relation);
        offset += relation.Size;
    }
}

template <class Visit> void for_each_cpu(const GROUP_AFFINITY* groups, WORD count, Visit visit) {
    for (WORD g = 0; g < count; ++g)
        for (unsigned bit = 0; bit < kGroupWidth; ++bit)
            if (groups[g].Mask & (KAFFINITY{1} << bit)) visit(cpu_id(groups[g].Group, bit));
}

} // namespace

struct CpuTopology::Impl {
    CpuTopologyInfo info;
};

CpuTopology::CpuTopology() : impl_(std::make_unique<Impl>()) {
    auto& info          = impl_->info;
    const auto allowed  = cpu_list(thread_affinity());
    const auto relations = processor_relations();

    std::map<std::uint32_t, std::uint32_t> cores; // cpu -> core ordinal
    std::uint32_t next_core = 0;
    struct Cache {
        std::uint32_t level;
        std::uint64_t bytes;
        std::uint32_t line_bytes;
        std::vector<std::uint32_t> cpus;
    };
    std::vector<Cache> caches;
    for_each_relation(relations, [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& relation) {
        if (relation.Relationship == RelationProcessorCore) {
            const auto& core = relation.Processor;
            for_each_cpu(core.GroupMask, core.GroupCount,
                         [&](std::uint32_t cpu) { cores.emplace(cpu, next_core); });
            ++next_core;
        } else if (relation.Relationship == RelationCache) {
            const auto& cache = relation.Cache;
            if (cache.Type != CacheData && cache.Type != CacheUnified) return;
            Cache entry{cache.Level, cache.CacheSize, cache.LineSize, {}};
            const WORD groups = cache.GroupCount ? cache.GroupCount : 1;
            for_each_cpu(cache.GroupMasks, groups,
                         [&](std::uint32_t cpu) { entry.cpus.push_back(cpu); });
            caches.push_back(std::move(entry));
        }
    });

    // Like the hwloc walk, each processor records its outermost data cache.
    std::map<std::size_t, std::uint32_t> cache_ids;
    for (const auto cpu : allowed) {
        CpuProcessor processor{.cpu = cpu};
        if (const auto core = cores.find(cpu); core != cores.end()) processor.core = core->second;
        std::optional<std::size_t> outermost;
        for (std::size_t i = 0; i < caches.size(); ++i) {
            if (std::find(caches[i].cpus.begin(), caches[i].cpus.end(), cpu) ==
                caches[i].cpus.end())
                continue;
            if (!outermost || caches[i].level > caches[*outermost].level) outermost = i;
        }
        if (outermost) {
            const auto [it, inserted] =
                cache_ids.emplace(*outermost, static_cast<std::uint32_t>(info.caches.size()));
            processor.cache = it->second;
            if (inserted) {
                const auto& cache = caches[*outermost];
                info.caches.push_back({it->second, cache.level, cache.bytes, cache.line_bytes});
            }
        }
        info.processors.push_back(processor);
    }
    if (info.processors.empty()) throw std::runtime_error("no available CPUs");
}

CpuTopology::~CpuTopology() = default;

const CpuTopologyInfo& CpuTopology::info() const noexcept { return impl_->info; }

CpuAffinity current_thread_affinity(const CpuTopology&) { return cpu_list(thread_affinity()); }

void bind_current_thread(const CpuTopology& topology, std::span<const std::uint32_t> cpus) {
    validate_cpu_affinity(topology.info(), cpus);
    GROUP_AFFINITY requested{};
    requested.Group = static_cast<WORD>(cpus.front() / kGroupWidth);
    for (const auto cpu : cpus) {
        if (cpu / kGroupWidth != requested.Group)
            throw std::invalid_argument("CPU affinity must stay within one processor group");
        requested.Mask |= KAFFINITY{1} << (cpu % kGroupWidth);
    }
    if (!::SetThreadGroupAffinity(::GetCurrentThread(), &requested, nullptr))
        fail("bind CPU thread");
    const auto actual = thread_affinity();
    if (actual.Group != requested.Group || actual.Mask != requested.Mask)
        throw std::runtime_error("CPU affinity did not match the requested set");
}

} // namespace ninfer
