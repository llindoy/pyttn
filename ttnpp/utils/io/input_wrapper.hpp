/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

 #ifndef PYTTN_UTILS_IO_INPUT_WRAPPER_HPP_
 #define PYTTN_UTILS_IO_INPUT_WRAPPER_HPP_

#include <iostream>
#include <sstream>
#include <regex>
#include <string>
#include <algorithm>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

namespace utils
{
namespace io
{



static std::string& remove_whitespace_and_to_lower(std::string& str)
{
    std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c){return std::tolower(c);});
    str.erase(std::remove_if(str.begin(), str.end(), [](unsigned char c){return (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f');}), str.end());
    return str;
}



template <typename T> 
class complex_from_string
{
public:
    using complex_type = std::complex<T>;
    static bool is_valid(const std::string& str)
    {
        std::regex x_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)$");   //for matching a purely real number
        std::regex iy_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij]$");  //for matching a purely imaginary number of the form yi
        std::regex x_yi_regex("^((-)?([0-9]+([.][0-9]*)?|[.][0-9]+))(([-+])?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij])$");   //for 
        std::regex yi_x_regex("^((-)?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij])(([-+])?([0-9]+([.][0-9]*)?|[.][0-9]+))$");   //for 
        std::smatch match;
        return  (std::regex_match(str, match, x_regex) || std::regex_match(str, match, iy_regex) || std::regex_match(str, match, x_yi_regex) || std::regex_match(str, match, yi_x_regex));
    }
    static complex_type get(const std::string& str)
    {
        T x = 0, y = 0;
        std::regex x_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)$");   //for matching a purely real number
        std::regex iy_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij]$");  //for matching a purely imaginary number of the form yi
        std::regex x_yi_regex("^((-)?([0-9]+([.][0-9]*)?|[.][0-9]+))(([-+])?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij])$");   //for 
        std::regex yi_x_regex("^((-)?([0-9]+([.][0-9]*)?|[.][0-9]+)[ij])(([-+])?([0-9]+([.][0-9]*)?|[.][0-9]+))$");   //for 
        std::smatch match;
        if(std::regex_match(str, match, x_regex)){x = std::stod(match[0].str());}
        else if(std::regex_match(str, match, iy_regex)){y = (match[1].matched ? -1.0 : 1.0)*std::stod(match[2].str());}
        else if(std::regex_match(str, match, x_yi_regex))
        {
            x = std::stod(match[1].str());
            y = (match[6].matched && match[6].str() == "-" ? -1.0 : 1.0) * std::stod(match[7].str());
        }
        else if(std::regex_match(str, match, yi_x_regex))
        {
            x = (match[6].matched && match[6].str() == "-" ? -1.0 : 1.0) * std::stod(match[7].str());
            y = (match[2].matched && match[2].str() == "-" ? -1.0 : 1.0) * std::stod(match[3].str());
        }
        else{RAISE_EXCEPTION("Unable to obtaind complex value from string.  Invalid string pattern.");}
        
        return complex_type(x, y);
    }
};  //complex_from_string


template <typename T> 
class float_from_string
{
public:
    static bool is_valid(const std::string& str)
    {
        std::regex x_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)$");   //for matching a purely real number
        std::smatch match;
        return  std::regex_match(str, match, x_regex) ;
    }
    static T get(const std::string& str)
    {
        T x = 0;
        std::regex x_regex("^(-)?([0-9]+([.][0-9]*)?|[.][0-9]+)$");   //for matching a purely real number
        std::smatch match;
        if(std::regex_match(str, match, x_regex)){x = std::stod(match[0].str());}
        else{RAISE_EXCEPTION("Unable to obtaind complex value from string.  Invalid string pattern.");}
        
        return x;
    }
};  //float_from_string
}
}
#endif // PYTTN_UTILS_IO_INPUT_WRAPPER_HPP_


