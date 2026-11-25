#ifndef TTNPP_LOGGING_INL_
#define TTNPP_LOGGING_INL_

#include "logging.hpp"

#ifdef SPDLOG_LIBRARY_FOUND
#include <spdlog/spdlog.h>

PYTTN_LOGGING_INLINE void logging::critical(std::string_view msg){spdlog::critical(msg);}
PYTTN_LOGGING_INLINE void logging::error(std::string_view msg){spdlog::error(msg);}
PYTTN_LOGGING_INLINE void logging::warn(std::string_view msg){spdlog::warn(msg);}
PYTTN_LOGGING_INLINE void logging::info(std::string_view msg){spdlog::info(msg);}
PYTTN_LOGGING_INLINE void logging::debug(std::string_view msg){spdlog::debug(msg);}
PYTTN_LOGGING_INLINE void logging::trace(std::string_view msg){spdlog::trace(msg);}

#else
#include <iostream>

PYTTN_LOGGING_INLINE void logging::critical(std::string_view msg){std::cerr << "critical:" << msg << std::endl;}
PYTTN_LOGGING_INLINE void logging::error(std::string_view msg){std::cerr << "error:" << msg << std::endl;}
PYTTN_LOGGING_INLINE void logging::warn(std::string_view msg){std::cerr << "warn:" << msg << std::endl;}
PYTTN_LOGGING_INLINE void logging::info(std::string_view msg){std::cout << "info:" << msg << std::endl;}
#ifdef DEBUG
PYTTN_LOGGING_INLINE void logging::debug(std::string_view msg){std::cout << "debug:" << msg << std::endl;}
#else
PYTTN_LOGGING_INLINE void logging::debug(std::string_view){}
#endif
PYTTN_LOGGING_INLINE void logging::trace(std::string_view){}

#endif

#endif //TTNPP_LOGGING_INL_
