# cython: language_level=3
"""Declarations of the UCX UCP/UCS C API used by the bindings.

Only the fields we touch are declared for each struct; Cython trusts the real
``<ucp/api/ucp.h>`` for the full layout, so partial declarations are safe.
``UCS_BIT(n)`` constants live in :mod:`ucx.enums` as ``1 << n``.

Handles (``ucp_context_h`` etc.) are opaque pointers. ``ucs_status_ptr_t``
(request handle or encoded error) is ``void *``; the ``UCS_PTR_*`` macros are
replicated in ``_ucx.pyx`` because Cython cannot call function-like macros.
``ucp_init`` is a header ``static inline`` over ``ucp_init_version``, so only
the latter is declared here.
"""

from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint32_t, uint64_t


ctypedef int ucs_status_t
ctypedef void* ucs_status_ptr_t

ctypedef void* ucp_context_h
ctypedef void* ucp_worker_h
ctypedef void* ucp_ep_h
ctypedef void* ucp_mem_h
ctypedef void* ucp_address_t

cdef extern from "ucp/api/ucp.h" nogil:
    ctypedef struct ucp_config_t:
        pass
    # --- library version (plain functions, resolved via dlsym) ---
    void ucp_get_version(unsigned *major_version, unsigned *minor_version,
                         unsigned *release_number)
    const char *ucp_get_version_string()
    const char *ucs_status_string(ucs_status_t status)

    # --- config ---
    ucs_status_t ucp_config_read(const char *env_prefix, const char *filename,
                                 ucp_config_t **config_p)
    void ucp_config_release(ucp_config_t *config)
    ucs_status_t ucp_config_modify(ucp_config_t *config, const char *name,
                                   const char *value)

    # --- context ---
    ctypedef struct ucp_params_t:
        uint64_t field_mask
        uint64_t features
        size_t request_size
        void *request_init
        void *request_cleanup
        uint64_t tag_sender_mask
        int mt_workers_shared
        size_t estimated_num_eps
        size_t estimated_num_ppn
        const char *name

    ucs_status_t ucp_init_version(unsigned api_major_version,
                                  unsigned api_minor_version,
                                  const ucp_params_t *params,
                                  const ucp_config_t *config,
                                  ucp_context_h *context_p)
    void ucp_cleanup(ucp_context_h context_p)

    ctypedef struct ucp_context_attr_t:
        uint64_t field_mask
        size_t request_size
        int thread_mode
        uint64_t memory_types
        char name[32]

    ucs_status_t ucp_context_query(ucp_context_h context_p,
                                   ucp_context_attr_t *attr)

    # --- worker ---
    # Field order matches <ucp/api/ucp.h> (cpu_mask is 16 x unsigned long).
    ctypedef struct ucp_worker_params_t:
        uint64_t field_mask
        int thread_mode
        unsigned long cpu_mask[16]
        unsigned events
        void *user_data
        int event_fd
        uint64_t flags
        const char *name
        size_t am_alignment
        uint64_t client_id

    ucs_status_t ucp_worker_create(ucp_context_h context,
                                   const ucp_worker_params_t *params,
                                   ucp_worker_h *worker_p)
    void ucp_worker_destroy(ucp_worker_h worker)

    ctypedef struct ucp_worker_attr_t:
        uint64_t field_mask
        int thread_mode
        uint32_t address_flags
        ucp_address_t *address
        size_t address_length
        size_t max_am_header
        char name[32]
        size_t max_debug_string

    ucs_status_t ucp_worker_query(ucp_worker_h worker,
                                  ucp_worker_attr_t *attr)
    void ucp_worker_release_address(ucp_worker_h worker,
                                    ucp_address_t *address)
    unsigned ucp_worker_progress(ucp_worker_h worker)
    ucs_status_t ucp_worker_wait(ucp_worker_h worker)
    ucs_status_t ucp_worker_arm(ucp_worker_h worker)
    ucs_status_t ucp_worker_signal(ucp_worker_h worker)
    ucs_status_t ucp_worker_get_efd(ucp_worker_h worker, int *fd)

    # --- endpoint ---
    # Only the leading fields are declared; the real struct continues with
    # err_mode/err_handler/user_data/flags/sockaddr/... which v1 never sets.
    ctypedef struct ucp_ep_params_t:
        uint64_t field_mask
        ucp_address_t *address

    ucs_status_t ucp_ep_create(ucp_worker_h worker,
                               const ucp_ep_params_t *params,
                               ucp_ep_h *ep_p)

    # Field order matches <ucp/api/ucp.h>; v1 only uses zeroed params.
    ctypedef union ucp_request_param_cb:
        void *send
        void *recv
        void *recv_stream
        void *recv_am

    ctypedef union ucp_request_param_recv_info:
        size_t *length
        void *tag_info

    ctypedef struct ucp_request_param_t:
        uint32_t op_attr_mask
        uint32_t flags
        void *request
        ucp_request_param_cb cb
        uint64_t datatype
        void *user_data
        void *reply_buffer
        int memory_type
        ucp_request_param_recv_info recv_info
        ucp_mem_h memh

    ucs_status_ptr_t ucp_ep_close_nbx(ucp_ep_h ep,
                                      const ucp_request_param_t *param)

    # --- memory ---
    ctypedef struct ucp_mem_map_params_t:
        uint64_t field_mask
        void *address
        size_t length
        unsigned flags
        unsigned prot
        int memory_type
        void *exported_memh_buffer

    ucs_status_t ucp_mem_map(ucp_context_h context,
                             const ucp_mem_map_params_t *params,
                             ucp_mem_h *memh_p)
    ucs_status_t ucp_mem_unmap(ucp_context_h context, ucp_mem_h memh)

    ctypedef struct ucp_mem_attr_t:
        uint64_t field_mask
        void *address
        size_t length
        int mem_type

    ucs_status_t ucp_mem_query(const ucp_mem_h memh, ucp_mem_attr_t *attr)

    # --- tag send/recv ---
    ucs_status_ptr_t ucp_tag_send_nbx(ucp_ep_h ep, const void *buffer,
                                      size_t count, uint64_t tag,
                                      const ucp_request_param_t *param)
    ucs_status_ptr_t ucp_tag_recv_nbx(ucp_worker_h worker, void *buffer,
                                      size_t count, uint64_t tag,
                                      uint64_t tag_mask,
                                      const ucp_request_param_t *param)

    # --- requests ---
    ucs_status_t ucp_request_check_status(void *request)

    ctypedef struct ucp_tag_recv_info_t:
        uint64_t sender_tag
        size_t length

    ucs_status_t ucp_tag_recv_request_test(void *request,
                                           ucp_tag_recv_info_t *info)
    void ucp_request_cancel(ucp_worker_h worker, void *request)
    void ucp_request_free(void *request)
