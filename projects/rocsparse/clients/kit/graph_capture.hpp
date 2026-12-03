/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Running a rocSPARSE call through a hipGraph: the call is recorded on a
// capture stream and then replayed. A routine that works when called directly
// can still fail here, for instance if it synchronizes the stream or reads a
// result back to the host in the middle of the computation. This is what the
// YAML option `graph_test: true` exercises.
//
#pragma once

#include "device_buffer.hpp"
#include "handles.hpp"

#include "rocsparse.h"

#include <hip/hip_runtime_api.h>

namespace rocsparse_kit
{
    // hipStreamBeginCapture is available from HIP 5.3.
    constexpr bool graph_capture_supported = (HIP_VERSION >= 50300000);

    // Calls fn() while the handle's stream is being captured, then instantiates
    // and launches the captured graph and waits for it. Returns what fn returned.
    // The handle is back on its original stream when this returns or throws.
    // Without capture support in HIP, fn is called directly.
    template <typename F>
    rocsparse_status run_in_graph(rocsparse_handle handle, F&& fn)
    {
#if HIP_VERSION >= 50300000
        hipStream_t old_stream = nullptr;
        throw_on_rocsparse_error("rocsparse_get_stream", rocsparse_get_stream(handle, &old_stream));

        // Work already queued on the handle's stream (an analysis stage, say)
        // produces data the captured call reads. The graph runs on another
        // stream, so that work has to be complete before the capture starts.
        throw_on_hip_error("hipStreamSynchronize", hipStreamSynchronize(old_stream));

        // Puts the handle back on its stream and destroys the capture stream.
        struct capture_stream
        {
            rocsparse_handle handle;
            hipStream_t      old_stream;
            hipStream_t      stream = nullptr;
            ~capture_stream()
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_set_stream",
                                                      rocsparse_set_stream(handle, old_stream));
                if(stream)
                {
                    rocsparse_clients_log_hip_error("hipStreamDestroy", hipStreamDestroy(stream));
                }
            }
        } capture{handle, old_stream};

        throw_on_hip_error("hipStreamCreate", hipStreamCreate(&capture.stream));
        throw_on_rocsparse_error("rocsparse_set_stream",
                                 rocsparse_set_stream(handle, capture.stream));
        throw_on_hip_error("hipStreamBeginCapture",
                           hipStreamBeginCapture(capture.stream, hipStreamCaptureModeGlobal));

        const rocsparse_status status = fn();

        hipGraph_t graph = nullptr;
        throw_on_hip_error("hipStreamEndCapture", hipStreamEndCapture(capture.stream, &graph));

        hipGraphExec_t   instance = nullptr;
        const hipError_t instantiate_status
            = hipGraphInstantiate(&instance, graph, nullptr, nullptr, 0);
        rocsparse_clients_log_hip_error("hipGraphDestroy", hipGraphDestroy(graph));
        throw_on_hip_error("hipGraphInstantiate", instantiate_status);

        hipError_t run_status = hipGraphLaunch(instance, capture.stream);
        if(run_status == hipSuccess)
        {
            run_status = hipStreamSynchronize(capture.stream);
        }
        rocsparse_clients_log_hip_error("hipGraphExecDestroy", hipGraphExecDestroy(instance));
        throw_on_hip_error("hipGraphLaunch", run_status);

        return status;
#else
        static_cast<void>(handle);
        return fn();
#endif
    }
}
