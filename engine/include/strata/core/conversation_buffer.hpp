#pragma once

#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace strata::core {

namespace conversation_buffer_detail {
// Where a segment's bytes come from: the process-wide segment pool (STRATA_PARK_SEGPOOL_MIB, conversation_segment_pool.hpp)
// when one is installed and has a free run for it, else ::operator new as always.  The pool decides by pointer on the way
// back, so allocate and deallocate always agree.
inline void* segment_alloc(size_t bytes) {
    if (SegmentPool* pool = segment_pool())
        if (void* p = pool->allocate(bytes)) return p;
    return ::operator new(bytes);
}
inline void segment_free(void* p, size_t bytes) noexcept {
    if (SegmentPool* pool = segment_pool())
        if (pool->deallocate(p, bytes)) return;
    ::operator delete(p);
}
}   // namespace conversation_buffer_detail

// Snapshot-owned host storage with copy-on-write segment sharing. Appending never
// relocates existing payloads; immutable prefix segments can be shared across
// borrowed/rewound snapshots and are deep-copied automatically on mutation.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer& other) : size_(other.size_) {
        segments_.reserve(other.segments_.size());
        for (const auto& s : other.segments_) {
            auto seg = std::make_shared<Segment>();
            seg->reserve(s.len);
            seg->resize_uninit(s.len);
            if (s.len) std::memcpy(seg->data(), s.buf->data(), s.len);
            segments_.push_back(SegmentRef{std::move(seg), s.len});
        }
    }
    ConversationBuffer& operator=(const ConversationBuffer& other) {
        if (this == &other) return *this;
        ConversationBuffer copy(other);
        *this = std::move(copy);
        return *this;
    }
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }
    /// Return an explicit zero-copy copy-on-write view sharing all underlying segments.
    ConversationBuffer share_cow() const {
        ConversationBuffer out;
        out.segments_ = segments_;
        out.size_ = size_;
        return out;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t segment_count() const { return segments_.size(); }
    bool has_shared_segments() const {
        for (const auto& segment : segments_)
            if (segment.shared()) return true;
        return false;
    }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(SegmentRef);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
    /// Vector directory overhead excluding segment backing storage.
    size_t directory_bytes() const { return segments_.capacity() * sizeof(SegmentRef); }
    /// Visit each backing segment's identity pointer, capacity, and shared flag (use_count > 1).
    template<class Fn> void visit_segments(Fn&& fn) const {
        for (const auto& segment : segments_)
            fn(static_cast<const void*>(segment.buf.get()), segment.capacity(), segment.shared());
    }
    /// Visit each segment's backing identity pointer and logical slice length in this buffer.
    template<class Fn> void visit_segment_slices(Fn&& fn) const {
        for (const auto& segment : segments_)
            fn(static_cast<const void*>(segment.buf.get()), segment.size());
    }
    /// Backing bytes uniquely owned by this buffer (excludes segments currently shared via CoW).
    size_t private_bytes() const {
        size_t n = 0;
        for (const auto& segment : segments_)
            if (!segment.shared()) n += segment.capacity();
        return n;
    }
    /// Backing bytes of segments that are currently shared (use_count > 1) and retained
    /// after `truncate_shared_prefix(keep)`. Used to compute net new physical RAM on CoW parks.
    size_t shared_prefix_bytes(size_t keep) const {
        if (!has_shared_segments()) return 0;
        const size_t limit = std::min(keep, size_);
        size_t covered = 0, shared_cap = 0;
        for (const auto& seg : segments_) {
            if (covered >= limit) break;
            if (seg.shared()) shared_cap += seg.capacity();
            covered += seg.size();
        }
        return shared_cap;
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        size_t total = bytes();
        if (n <= size_) return total;
        const size_t spare = (segments_.empty() || segments_.back().shared())
            ? 0
            : segments_.back().capacity() - segments_.back().size();
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), size_ != 0, size_))) return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(SegmentRef) || !add(total, count * sizeof(SegmentRef)))) return SIZE_MAX;
        return total;
    }
    /// Exact allocation peak for `truncate_shared_prefix(keep)` followed by `resize*(n)`.
    /// Matches `allocation_peak(n)` when no segments are shared or `keep >= size_`.
    size_t allocation_peak_after_truncate(size_t keep, size_t n) const {
        if (!has_shared_segments() || keep >= size_) return allocation_peak(n);
        size_t kept_size = 0, kept_count = 0, total = segments_.capacity() * sizeof(SegmentRef);
        size_t last_cap = 0, last_len = 0;
        bool last_shared = false;
        for (const auto& seg : segments_) {
            if (kept_size >= keep) break;
            const size_t take = std::min(seg.size(), keep - kept_size);
            if (!add(total, seg.capacity())) return SIZE_MAX;
            kept_size += take;
            ++kept_count;
            last_cap = seg.capacity();
            last_len = take;
            last_shared = seg.shared();
        }
        if (n <= kept_size) return total;
        const size_t spare = (kept_count == 0 || last_shared) ? 0 : (last_cap - last_len);
        const size_t extra = n - kept_size - std::min(n - kept_size, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes : last_cap, kept_size != 0, kept_size)))
            return SIZE_MAX;
        size_t count = kept_count;
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(SegmentRef) || !add(total, count * sizeof(SegmentRef)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    void resize_impl(size_t n, const uint8_t* value) {
        if (n > size_) {
            const size_t held = size_;
            const bool growing = held != 0;
            const size_t spare = (segments_.empty() || segments_.back().shared())
                ? 0
                : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                auto& back = segments_.back();
                if (back.buf->size() != back.len) back.buf->resize_uninit(back.len);
                if (value) back.buf->resize_fill(back.len + extend, *value);
                else back.buf->resize_uninit(back.len + extend);
                back.len += extend;
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                auto seg = std::make_shared<Segment>();
                seg->reserve(segment_capacity(count, previous, growing, held));
                if (value) seg->resize_fill(count, *value);
                else seg->resize_uninit(count);
                segments_.push_back(SegmentRef{std::move(seg), count});
                size_ += count;
                progress_beat();   // #2049: zero-filling 16 MiB of fresh pages is slow when the host is paging
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back().size() >= n) {
                size_ -= segments_.back().size();
                segments_.pop_back();
            }
            if (size_ > n) {
                const size_t new_len = segments_.back().size() - (size_ - n);
                segments_.back().len = new_len;
                if (!segments_.back().shared()) segments_.back().buf->resize_uninit(new_len);
            }
            size_ = n;
        }
    }
    void pop_back() { resize(size_ - 1); }
    // resize() without the zero fill of what it adds (the fresh pages are not touched here): only for a caller that
    // writes every added byte before anything reads it (STRATA_PARK_ASYNC's background copy)
    void resize_for_overwrite(size_t n) { resize_impl(n, nullptr); }
    /// Drop shared tail segments past `keep` and narrow a shared boundary segment's view to `keep`
    /// without mutating or copying the underlying shared storage. No-op when no segment is shared.
    void truncate_shared_prefix(size_t keep) {
        if (keep >= size_ || !has_shared_segments()) return;
        resize_impl(keep, nullptr);
    }

    // Allocation ranges include the spare capacity in the final segment.
    template<class Fn> bool visit_allocations(Fn fn) const {
        for (size_t i = 0; i < segments_.size(); ++i)
            if (!fn(segments_[i].data(), segments_[i].capacity(), i)) return false;
        return true;
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    // Non-const visit detaches (copy-on-write) any shared segment before exposing writable pointers.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        if (offset > size_ || count > size_ - offset) return false;
        size_t begin = 0;
        for (size_t i = 0; i < segments_.size() && count; ++i) {
            const size_t end = begin + segments_[i].size();
            if (offset < end) {
                ensure_unique(i);
                const size_t n = std::min(count, end - offset);
                if (!fn(segments_[i].data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        if (offset > size_ || count > size_ - offset) return false;
        size_t begin = 0;
        for (const auto& segment : segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + (at - offset), p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (!(left.buf.get() == right.buf.get() && x == y) &&
                std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    // Raw backing segment backed by SegmentPool / ::operator new. Unlike std::vector with a custom allocator,
    // resize_uninit() is guaranteed O(1) with zero memset on MSVC STL so resize_for_overwrite() never touches warm pages.
    class RawSegment {
    public:
        RawSegment() = default;
        ~RawSegment() { if (data_) conversation_buffer_detail::segment_free(data_, cap_); }
        RawSegment(const RawSegment&) = delete;
        RawSegment& operator=(const RawSegment&) = delete;
        uint8_t* data() noexcept { return data_; }
        const uint8_t* data() const noexcept { return data_; }
        size_t size() const noexcept { return size_; }
        size_t capacity() const noexcept { return cap_; }
        void reserve(size_t new_cap) {
            if (new_cap <= cap_) return;
            auto* p = static_cast<uint8_t*>(conversation_buffer_detail::segment_alloc(new_cap));
            if (size_ && data_) std::memcpy(p, data_, size_);
            if (data_) conversation_buffer_detail::segment_free(data_, cap_);
            data_ = p;
            cap_ = new_cap;
        }
        void resize_uninit(size_t n) {
            if (n > cap_) reserve(n);
            size_ = n;
        }
        void resize_fill(size_t n, uint8_t v) {
            if (n > cap_) reserve(n);
            if (n > size_) std::memset(data_ + size_, v, n - size_);
            size_ = n;
        }
    private:
        uint8_t* data_ = nullptr;
        size_t size_ = 0;
        size_t cap_ = 0;
    };
    using Segment = RawSegment;
    struct SegmentRef {
        std::shared_ptr<Segment> buf;
        size_t len = 0;
        uint8_t* data() { return buf->data(); }
        const uint8_t* data() const { return buf->data(); }
        size_t size() const { return len; }
        size_t capacity() const { return buf->capacity(); }
        bool shared() const { return buf.use_count() > 1; }
    };
    void ensure_unique(size_t idx) {
        if (!segments_[idx].shared()) return;
        auto copy = std::make_shared<Segment>();
        const size_t keep = segments_[idx].len;
        copy->reserve(keep);
        copy->resize_uninit(keep);
        if (keep) std::memcpy(copy->data(), segments_[idx].buf->data(), keep);
        segments_[idx].buf = std::move(copy);
    }
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held) {
        if (!growing) return count;
        const size_t geometric = std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2));
        return std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    std::vector<SegmentRef> segments_;
    size_t size_ = 0;
};

// The caller has validated non-overlapping CPU ranges and grown `parked` to
// max(active_bytes, parked_bytes).  No allocation or address change occurs.
// `written` becomes true before the first destination byte is changed.
inline bool conversation_buffer_exchange(ConversationBuffer& parked, uint8_t* active,
                                         size_t active_bytes, size_t parked_bytes,
                                         uint8_t* scratch, size_t block_bytes, bool& written) {
    if (!scratch || !block_bytes || (!active && (active_bytes || parked_bytes)) ||
        parked.size() < std::max(active_bytes, parked_bytes)) return false;
    auto copy = [](void* dst, const void* src, size_t bytes) {
        constexpr size_t step = size_t(1) << 20;
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        for (size_t at = 0; at < bytes;) {
            const size_t n = std::min(step, bytes - at);
            std::memcpy(d + at, s + at, n);
            at += n;
            progress_beat();
        }
    };
    const size_t common = std::min(active_bytes, parked_bytes);
    for (size_t at = 0; at < common;) {
        const size_t n = std::min(block_bytes, common - at);
        copy(scratch, active + at, n);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                copy(active + pos, p, count);
                copy(p, scratch + (pos - at), count);
                return true;
            })) return false;
        at += n;
    }
    const size_t end = std::max(active_bytes, parked_bytes);
    for (size_t at = common; at < end;) {
        const size_t n = std::min(block_bytes, end - at);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                if (active_bytes > parked_bytes) copy(p, active + pos, count);
                else copy(active + pos, p, count);
                return true;
            })) return false;
        at += n;
    }
    return true;
}

} // namespace strata::core
