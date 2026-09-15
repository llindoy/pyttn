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

#include <linalg/linalg.cuh>
#include "../../linalg/backend.hpp"
#include <sstream>


void initialise_cuda_backend(py::module &m)
{
    using namespace linalg;

    using size_type = typename linalg::traits<cuda_backend>::size_type;

    py::class_<cuda_environment>(m, "environment")
        .def(py::init(), "Default construct an empty cuda environment.")
        .def(py::init<int, int>(), R"mydelim(
            Construct a cuda environment specifying the device id and number of streams

            :param device_id: The cuda device index
            :type device_id: int
            :param nstreams: The number of cuda streams to use
            :type nstreams: int
            )mydelim")
        .def("init", &cuda_environment::init, py::arg(), py::arg("nstreams") = 1, py::arg("non_blocking_streams") = false, R"mydelim(
            Construct a cuda environment specifying the device id and number of streams

            :param device_id: The cuda device index
            :type device_id: int
            :param nstreams: The number of cuda streams to use
            :type nstreams: int, Optional
            :param non_blocking_streams: Whether to create every stream, index 0 included, as a
                non blocking stream rather than using the legacy default (null) stream for index 0.
                This is required for work issued to different streams to genuinely overlap, but it
                removes the implicit ordering that the backend's remaining null stream cudaMemcpy
                calls rely on, so it is opt in. (Default: False)
            :type non_blocking_streams: bool, Optional
            )mydelim")
        .def("destroy", &cuda_environment::destroy, R"mydelim(
            Destroys the cuda environment object deallocating any internal memory.
            )mydelim")
        .def("is_initialised", &cuda_environment::is_initialised, R"mydelim(
            :returns: Whether or not the cuda_environment object has been successfully initialised.
            "rtype: bool
            )mydelim")
        .def("non_blocking_streams", &cuda_environment::non_blocking_streams, R"mydelim(
            :returns: Whether the environment's streams were created as non blocking streams.
            :rtype: bool
            )mydelim")
        .def("nstreams", &cuda_environment::nstreams, R"mydelim(
            :returns: The number of cuda streams held by the environment.
            :rtype: int
            )mydelim")
        .def("stream_synchronise", [](const cuda_environment &e, py::object id)
             {
                if(id.is_none()){ e.stream_synchronise(); }
                else { e.stream_synchronise(id.cast<cuda_environment::size_type>()); } }, py::arg("id") = py::none(), R"mydelim(
            Wait for the work queued on one of the environment's streams to complete.  In contrast
            to backend.synchronise() this does not act as a whole device barrier.

            :param id: The stream index to wait on, or None for the calling thread's current stream. (Default: None)
            :type id: int, Optional
            )mydelim")
        .def("synchronise_all_streams", &cuda_environment::synchronise_all_streams, R"mydelim(
            Wait for the work queued on every stream held by the environment to complete.
            )mydelim")
        .def_static("number_of_devices", &cuda_environment::number_of_devices, R"mydelim(
            :returns: The number of cuda devices available on the system
            :rtype: int
        )mydelim")
        .def("list_devices", []()
             {
                std::ostringstream oss;
                cuda_environment::list_devices(oss);
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda_environmen properties
            :rtype: str
            )mydelim")
        .def("__str__", [](const cuda_environment &o)
             {
                std::ostringstream oss;
                oss << o;
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda_environmen properties
            :rtype: str
            )mydelim");

    // expose the ttn node class.  This is our core tensor network object.
    py::class_<cuda_backend>(m, "backend")
        .def_static("environment", &cuda_backend::environment, py::return_value_policy::reference, R"mydelim(
            Access the cuda environment parameters bound to the backend object.
            )mydelim")
        .def_static("initialise", [](size_type device_id, size_type nstreams, bool non_blocking_streams)
                    { cuda_backend::initialise(device_id, nstreams, non_blocking_streams); }, py::arg("device_id") = 0, py::arg("nstreams") = 1, py::arg("non_blocking_streams") = false, R"mydelim(
            Initialise cuda backend passing a user defined environment object.

            :param device_id: The device id used for the cuda backend (Default: 0)
            :type device_id: int, optional
            :param nstreams: The maximum number of streams to use (Default: 1)
            :type nstreams: int, optional
            :param non_blocking_streams: Whether to create every stream, index 0 included, as a
                non blocking stream rather than using the legacy default (null) stream for index 0.
                This is required for work issued to different streams to genuinely overlap, but it
                removes the implicit ordering that the backend's remaining null stream cudaMemcpy
                calls rely on, so it is opt in. (Default: False)
            :type non_blocking_streams: bool, optional
            )mydelim")
        .def_static("destroy", &cuda_backend::destroy, R"mydelim(
            Clear the cuda_backend object.   Free any resources allocated.
            )mydelim")
        .def_static("device_properties", []()
                    {
                std::ostringstream oss;
                cuda_backend::device_properties(oss);
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda device properties
            :rtype: str
            )mydelim")
        .def_static("nstreams", &cuda_backend::nstreams, R"mydelim(
            :returns: The number of cuda streams the backend was initialised with.
            :rtype: int
            )mydelim")
        .def_static("non_blocking_streams", &cuda_backend::non_blocking_streams, R"mydelim(
            :returns: Whether the backend's streams were created as non blocking streams.
            :rtype: bool
            )mydelim")
        .def_static("stream_id", &cuda_backend::stream_id, R"mydelim(
            :returns: The stream index currently selected on the calling thread (default: 0).
            :rtype: int
            )mydelim")
        .def_static("set_stream_id", &cuda_backend::set_stream_id, py::arg("id"), R"mydelim(
            Select a stream, and its associated cublas/cusolver/cusparse handles, for use by
            subsequent operations on the calling thread.  This selection is per-thread, so
            different threads may select different streams concurrently.

            :param id: The stream index to select, in ``[0, nstreams())``.
            :type id: int
            )mydelim")
        .def_static("reset_stream_id", &cuda_backend::reset_stream_id, R"mydelim(
            Reset the calling thread's selected stream back to stream 0.
            )mydelim");
}

