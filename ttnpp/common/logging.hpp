#ifndef TTNPP_LOGGING_HPP_
#define TTNPP_LOGGING_HPP_

#include <string_view>
#include <array>


template <std::string_view const&... Strs>
struct join
{
    // Join all strings into a single std::array of chars
    static constexpr auto impl() noexcept
    {
        constexpr std::size_t len = (Strs.size() + ... + 0);
        std::array<char, len + 1> _arr{};
        auto append = [i = 0, &_arr](auto const& s) mutable {
            for (auto c : s) _arr[i++] = c;
        };
        (append(Strs), ...);
        _arr[len] = 0;
        return _arr;
    }
    // Give the joined string static storage
    static constexpr auto arr = impl();
    // View as a std::string_view
    static constexpr std::string_view value = std::string_view(arr.data(), (arr.size() - 1));
};  //struct join
// Helper to get the value out
template <std::string_view const&... Strs>
static constexpr auto join_v = join<Strs...>::value;

// Plain functions so that the logging backend (spdlog/fmt) is compiled once.  Definitions live in logging.inl, which is
// included here unless PYTTN_EXTERN_LOGGING is set, in which case one translation unit includes it instead.
struct logging
{
    static void critical(std::string_view msg);
    static void error(std::string_view msg);
    static void warn(std::string_view msg);
    static void info(std::string_view msg);
    static void debug(std::string_view msg);
    static void trace(std::string_view msg);
};   //struct logging

#ifndef PYTTN_EXTERN_LOGGING
#define PYTTN_LOGGING_INLINE inline
#include "logging.inl"
#endif

#endif //TTNPP_LOGGING_HPP_
