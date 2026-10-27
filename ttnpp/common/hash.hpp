/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

#ifndef PYTTN_COMMON_HASH_HPP_
#define PYTTN_COMMON_HASH_HPP_

#include <cstdint>

namespace common
{
    // The 64 bit golden ratio increment, 2^64 / phi
    inline constexpr std::uint64_t golden_ratio_64 = 0x9E3779B97F4A7C15ull;

    // The splitmix64 finaliser: a bijective mix of the bits of x
    constexpr std::uint64_t mix64(std::uint64_t x)
    {
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    // Combine the value v into the hash h
    constexpr std::uint64_t hash_combine(std::uint64_t h, std::uint64_t v) { return mix64(h + golden_ratio_64 + v); }
}

#endif // PYTTN_COMMON_HASH_HPP_
