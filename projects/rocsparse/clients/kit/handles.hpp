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
// Owners for the rocSPARSE objects a test creates: the handle and the generic
// API descriptors. Each one calls the public create function in its
// constructor and the matching destroy function in its destructor, and converts
// to the raw C handle. They hold no data and hide no call: the arrays a
// descriptor points at are passed in by the caller, who keeps owning them.
//
#pragma once

#include "../include/rocsparse_clients_log.hpp"
#include "type_dispatch.hpp"

#include "rocsparse.h"

#include <sstream>
#include <stdexcept>
#include <string>

namespace rocsparse_kit
{
    // Throws std::runtime_error naming the failed call.
    inline void throw_on_rocsparse_error(const char* call, rocsparse_status status)
    {
        if(status == rocsparse_status_success)
        {
            return;
        }
        std::ostringstream message;
        message << call << " failed: " << rocsparse_get_status_name(status) << " ("
                << static_cast<int>(status) << ")";
        throw std::runtime_error(message.str());
    }

    class handle
    {
        rocsparse_handle m_handle = nullptr;

    public:
        handle()
        {
            throw_on_rocsparse_error("rocsparse_create_handle", rocsparse_create_handle(&m_handle));
        }
        handle(const handle&)            = delete;
        handle& operator=(const handle&) = delete;
        ~handle()
        {
            rocsparse_clients_log_rocsparse_error("rocsparse_destroy_handle",
                                                  rocsparse_destroy_handle(m_handle));
        }
        operator rocsparse_handle() const
        {
            return m_handle;
        }
    };

    // A sparse matrix descriptor over arrays owned by the caller.
    class spmat_descr
    {
        rocsparse_spmat_descr m_descr = nullptr;

    public:
        // CSR: row_ptr has m + 1 entries of type I; col_ind and val have nnz
        // entries of types J and T. All three are device pointers.
        template <typename I, typename J, typename T>
        static spmat_descr
            csr(J m, J n, I nnz, I* row_ptr, J* col_ind, T* val, rocsparse_index_base base)
        {
            spmat_descr descr;
            throw_on_rocsparse_error("rocsparse_create_csr_descr",
                                     rocsparse_create_csr_descr(&descr.m_descr,
                                                                static_cast<int64_t>(m),
                                                                static_cast<int64_t>(n),
                                                                static_cast<int64_t>(nnz),
                                                                row_ptr,
                                                                col_ind,
                                                                val,
                                                                indextype_of<I>(),
                                                                indextype_of<J>(),
                                                                base,
                                                                datatype_of<T>()));
            return descr;
        }

        spmat_descr() = default;
        spmat_descr(spmat_descr&& other) noexcept
            : m_descr(other.m_descr)
        {
            other.m_descr = nullptr;
        }
        spmat_descr(const spmat_descr&)            = delete;
        spmat_descr& operator=(const spmat_descr&) = delete;
        ~spmat_descr()
        {
            if(m_descr)
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_destroy_spmat_descr",
                                                      rocsparse_destroy_spmat_descr(m_descr));
            }
        }
        operator rocsparse_spmat_descr() const
        {
            return m_descr;
        }
    };

    // A dense vector descriptor over a device array owned by the caller.
    class dnvec_descr
    {
        rocsparse_dnvec_descr m_descr = nullptr;

    public:
        template <typename T>
        dnvec_descr(int64_t size, T* values)
        {
            throw_on_rocsparse_error(
                "rocsparse_create_dnvec_descr",
                rocsparse_create_dnvec_descr(&m_descr, size, values, datatype_of<T>()));
        }
        dnvec_descr(const dnvec_descr&)            = delete;
        dnvec_descr& operator=(const dnvec_descr&) = delete;
        ~dnvec_descr()
        {
            if(m_descr)
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_destroy_dnvec_descr",
                                                      rocsparse_destroy_dnvec_descr(m_descr));
            }
        }
        operator rocsparse_dnvec_descr() const
        {
            return m_descr;
        }
    };
}
