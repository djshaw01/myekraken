#ifndef MYEKRAKEN_SCREENCAP_FFI_H
#define MYEKRAKEN_SCREENCAP_FFI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MkScStream MkScStream;

typedef int32_t MkScSourceKind;
enum {
    MK_SC_KIND_DISPLAY = 1,
    MK_SC_KIND_APPLICATION = 2
};

typedef struct {
    MkScSourceKind kind;
    uint32_t display_id;
    int32_t process_id;
    const char *id_utf8;
    const char *name_utf8;
} MkScSourceInfo;

typedef struct {
    const MkScSourceInfo *items;
    uint32_t count;
} MkScSourceList;

typedef int32_t MkScStatus;
enum {
    MK_SC_OK = 0,
    MK_SC_ERR_PERMISSION_DENIED = 1,
    MK_SC_ERR_SOURCE_UNAVAILABLE = 2,
    MK_SC_ERR_UNSUPPORTED_FORMAT = 3,
    MK_SC_ERR_STREAM_FAILED = 4,
    MK_SC_ERR_INVALID_ARG = 5
};

typedef void (*MkScAudioCallback)(
    void *user_data,
    const float *left,
    const float *right,
    uint32_t frame_count,
    double sample_rate,
    uint64_t host_time
);

typedef void (*MkScEventCallback)(
    void *user_data,
    MkScStatus status,
    const char *message_utf8
);

#ifndef MYEKRAKEN_SCREENCAP_SWIFT_IMPL
bool mk_sc_has_permission(void);
bool mk_sc_request_permission(void);

MkScStatus mk_sc_list_sources(MkScSourceList *out_list);
void mk_sc_free_source_list(MkScSourceList list);

MkScStatus mk_sc_start_system(
    uint32_t display_id,
    MkScAudioCallback on_audio,
    MkScEventCallback on_event,
    void *user_data,
    MkScStream **out_stream,
    char *err_buf,
    uint32_t err_buf_len
);

MkScStatus mk_sc_start_application(
    const char *bundle_id_utf8,
    MkScAudioCallback on_audio,
    MkScEventCallback on_event,
    void *user_data,
    MkScStream **out_stream,
    char *err_buf,
    uint32_t err_buf_len
);

void mk_sc_stop(MkScStream *stream);
#endif

#ifdef __cplusplus
}
#endif

#endif
