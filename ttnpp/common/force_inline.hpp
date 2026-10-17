/**
 * This file is part of the pyTTN package.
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

#ifndef PYTTN_COMMON_FORCE_INLINE_HPP_
#define PYTTN_COMMON_FORCE_INLINE_HPP_

// Forces inlining of the thin per call layers (dispatch, buffer accessors, the small matrix gemm path) whose cost
// is the call itself, so that the inliner's size budget in large callers never leaves them out of line.
#if defined(__GNUC__) || defined(__clang__)
#define PYTTN_FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYTTN_FORCE_INLINE __forceinline
#else
#define PYTTN_FORCE_INLINE inline
#endif

#endif
