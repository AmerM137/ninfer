#include "core/io/file.h"
#include "core/io/file_internal.h"

#include <windows.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <malloc.h>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer::io {
namespace {

constexpr std::size_t kDefaultDirectAlignment = 4096;
// ReadFile takes a DWORD count; keep each call well below it and sector aligned.
constexpr std::size_t kMaximumReadBytes = 1ULL << 30;

HANDLE native(std::intptr_t descriptor) { return reinterpret_cast<HANDLE>(descriptor); }

[[noreturn]] void fail_win32(const std::filesystem::path& path, const char* operation,
                             DWORD error = ::GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(),
                            path.string() + ": " + operation);
}

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation, int error) {
    throw std::system_error(error, std::generic_category(), path.string() + ": " + operation);
}

void close_native(std::intptr_t descriptor) {
    if (descriptor >= 0) ::CloseHandle(native(descriptor));
}

// Positional read. Returns the transferred byte count; zero at end of file.
std::size_t read_at(const std::filesystem::path& path, std::intptr_t descriptor,
                    std::uint64_t offset, void* destination, std::size_t bytes,
                    const char* operation) {
    check_file_offset(offset);
    OVERLAPPED position{};
    position.Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
    position.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD transferred   = 0;
    if (!::ReadFile(native(descriptor), destination, static_cast<DWORD>(bytes), &transferred,
                    &position)) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_HANDLE_EOF) return 0;
        fail_win32(path, operation, error);
    }
    return transferred;
}

// Unbuffered reads require the volume's sector size for offsets, sizes and buffer addresses.
std::size_t direct_alignment(const std::filesystem::path& path, HANDLE handle) {
    FILE_STORAGE_INFO storage{};
    if (!::GetFileInformationByHandleEx(handle, FileStorageInfo, &storage, sizeof(storage)))
        return kDefaultDirectAlignment;
    std::size_t alignment = kDefaultDirectAlignment;
    alignment = std::max<std::size_t>(alignment, storage.LogicalBytesPerSector);
    alignment = std::max<std::size_t>(alignment,
                                      storage.FileSystemEffectivePhysicalBytesPerSectorForAtomicity);
    if (!std::has_single_bit(alignment)) fail(path, "unsupported direct I/O alignment", EINVAL);
    return alignment;
}

} // namespace

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, ReadMode mode) : path_(path) {
    if (mode != ReadMode::Buffered && mode != ReadMode::Direct)
        throw std::invalid_argument("invalid file read mode");
    const DWORD flags = mode == ReadMode::Direct ? FILE_FLAG_NO_BUFFERING
                                                 : FILE_ATTRIBUTE_NORMAL;
    HANDLE handle = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail_win32(path, "open");
    view_.descriptor = reinterpret_cast<std::intptr_t>(handle);
    view_.mode       = mode;
    try {
        if (::GetFileType(handle) != FILE_TYPE_DISK) fail(path, "expected regular file", EINVAL);
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle, &size)) fail_win32(path, "query file size");
        if (size.QuadPart < 0) fail(path, "expected regular file", EINVAL);
        view_.bytes = static_cast<std::uint64_t>(size.QuadPart);
        if (mode == ReadMode::Direct) {
            const auto alignment   = direct_alignment(path, handle);
            view_.memory_alignment = alignment;
            view_.offset_alignment = alignment;
            if (view_.bytes) {
                // Confirm the volume accepts unbuffered reads at this alignment.
                std::unique_ptr<void, decltype(&::_aligned_free)> probe(
                    ::_aligned_malloc(alignment, alignment), &::_aligned_free);
                if (!probe) throw std::bad_alloc();
                (void)read_direct(0, {static_cast<std::byte*>(probe.get()), alignment});
            }
        }
    } catch (...) {
        close_native(view_.descriptor);
        view_.descriptor = -1;
        throw;
    }
}

ReadOnlyFile::~ReadOnlyFile() { close_native(view_.descriptor); }

ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&& other) noexcept
    : path_(std::move(other.path_)), view_(std::exchange(other.view_, {})) {}

ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&& other) noexcept {
    if (this != &other) {
        close_native(view_.descriptor);
        path_ = std::move(other.path_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

void ReadOnlyFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (view_.mode != ReadMode::Buffered || view_.descriptor < 0)
        throw std::invalid_argument("read_exact requires a buffered file");
    if (offset > view_.bytes || destination.size() > view_.bytes - offset)
        fail(path_, "read exceeds file length", ENODATA);
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto n = read_at(path_, view_.descriptor, offset, destination.data(), count, "read");
        if (!n) fail(path_, "unexpected EOF", ENODATA);
        offset += n;
        destination = destination.subspan(n);
    }
}

std::size_t ReadOnlyFile::read_direct(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    validate_direct_read(view_, offset, destination);
    if (destination.empty()) return 0;
    // Like pread, one call may return fewer bytes than requested; callers continue from there.
    const auto count = std::min(destination.size(), kMaximumReadBytes);
    return read_at(path_, view_.descriptor, offset, destination.data(), count, "direct read");
}

} // namespace ninfer::io
