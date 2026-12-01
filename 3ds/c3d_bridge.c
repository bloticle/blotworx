/*
 * Blotworx Engine - High-performance C FFI bridge to libctru & citro3d (PICA200 GPU + NDSP Audio)
 * for the native Rust armv6k-nintendo-3ds (target_os = "horizon") runtime.
 */
#include <3ds.h>
#include <citro3d.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vshader_shbin.h"

#define DISPLAY_TRANSFER_FLAGS \
    (GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) | \
     GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) | GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGB8) | \
     GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO))

#define MAX_PICA_TEXTURES 1024
#define MAX_UI_TEXTURES   32
#define UI_TEX_HANDLE_BASE 10001u
#define UI_MAX_QUADS      1536
#define UI_MAX_VERTS      (UI_MAX_QUADS * 4)
#define UI_MAX_INDICES    (UI_MAX_QUADS * 6)

#define AUDIO_SLOTS       16
#define AUDIO_MAX_FRAMES  512

typedef struct {
    uint32_t k_down;
    uint32_t k_held;
    uint32_t k_up;
    int16_t  cpad_x;
    int16_t  cpad_y;
    int16_t  cstick_x;
    int16_t  cstick_y;
    uint16_t touch_x;
    uint16_t touch_y;
    uint8_t  touching;
    uint8_t  _pad[3];
    float    slider_3d;
} Bw3dsInput;

typedef struct {
    float    pos[3];
    float    uv[2];
    uint8_t  rgba[4];
    int8_t   nrm[4];
} Bw3dsVert;

/* 2 MB main thread stack (for Rust + Lua + Havok + NIF) and 20 MB linear heap for PICA200 VBOs & textures */
u32 __stacksize__           = 2 * 1024 * 1024;
u32 __ctru_linear_heap_size = 20 * 1024 * 1024;

static DVLB_s*           g_dvlb = NULL;
static shaderProgram_s   g_program;
static int               g_uLoc_proj = -1;
static int               g_uLoc_modelView = -1;
static int               g_uLoc_lightDir = -1;
static int               g_uLoc_materialTint = -1;
static int               g_uLoc_uvScaleBias = -1;
static int               g_uLoc_lightParams = -1;
static int               g_uLoc_rimColor = -1;
static C3D_RenderTarget* g_targetLeft = NULL;
static C3D_RenderTarget* g_targetRight = NULL;
static C3D_RenderTarget* g_targetBottom = NULL;
static C3D_RenderTarget* g_curTarget = NULL;
static C3D_Tex           g_whiteTex;
static C3D_Tex           g_texPool[MAX_PICA_TEXTURES];
static uint8_t           g_texUsed[MAX_PICA_TEXTURES];
static C3D_Tex           g_uiTexPool[MAX_UI_TEXTURES];
static uint8_t           g_uiTexUsed[MAX_UI_TEXTURES];
static C3D_Mtx           g_curView;
static C3D_FogLut        g_fogLut;
static float             g_fogLutDensity = -1.0f;
static uint32_t          g_fogColor = 0;
static bool              g_fogActive = false;
static bool              g_tevOutline = false;
static uint32_t          g_lastOutlineColor = 0;
static const void*       g_lastVbo = NULL;
static uint32_t          g_lastTex = 0xFFFFFFFFu;
static int               g_lastCull = -1;
static int               g_lastBlend = -99;
static uint8_t           g_lastAlphaRef = 0xFFu;
static bool              g_lastModelIdentity = false;
static float             g_lastTint[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
static float             g_lastUvSb[4] = {-999.0f, -999.0f, -999.0f, -999.0f};
static float             g_lastLightP[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
static float             g_lastRimCol[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
static bool              g_inited = false;
static bool              g_inFrame = false;

/* 2D UI Quad Batcher (double-buffered linear VBO so GPU never reads while CPU writes next frame!) */
static Bw3dsVert*        g_uiVbo[2] = {NULL, NULL};
static uint16_t*         g_uiIbo = NULL;
static int               g_uiBufIdx = 0;
static uint32_t          g_uiVertCursor = 0;
static uint32_t          g_uiBatchStartQuad = 0;
static uint32_t          g_uiBatchQuads = 0;
static uint32_t          g_uiBatchTex = 0;

/* Dual Hardware Audio State (NDSP when dspfirm.cdc exists, automatic CSND fallback otherwise!) */
#define CSND_RING_FRAMES  8192u
#define CSND_RING_MASK    (CSND_RING_FRAMES - 1u)
static int               g_audioBackend = 0; /* 0=none, 1=NDSP, 2=CSND */
static bool              g_ndspReady = false;
static bool              g_csndReady = false;
static bool              g_audioInited = false;
static ndspWaveBuf       g_audioBufs[AUDIO_SLOTS];
static int16_t*          g_audioPcm = NULL;
static int               g_audioNextSlot = 0;
static int16_t*          g_csndRingL = NULL;
static int16_t*          g_csndRingR = NULL;
static uint64_t          g_csndStartTick = 0;
static uint32_t          g_csndRate = 16000;
static uint64_t          g_csndWriteFrame = 0;
static uint64_t          g_csndSlotEnd[AUDIO_SLOTS];
static int               g_csndNextSlot = 0;

static inline unsigned morton_8x8(unsigned x, unsigned y) {
    static const uint8_t lut_x[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static const uint8_t lut_y[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
    return (unsigned)(lut_x[x & 7u] | lut_y[y & 7u]);
}

static uint32_t clamp_pow2_dim(uint32_t v, uint32_t max_dim) {
    if (v <= 8) return 8;
    if (v <= 16) return 16;
    if (v <= 32 || max_dim <= 32) return 32;
    if (v <= 64 || max_dim <= 64) return 64;
    if (v <= 128 || max_dim <= 128) return 128;
    return 256;
}

static inline void colmajor_to_c3d_mtx(C3D_Mtx* out, const float* m) {
    out->r[0] = FVec4_New(m[0], m[4], m[8],  m[12]);
    out->r[1] = FVec4_New(m[1], m[5], m[9],  m[13]);
    out->r[2] = FVec4_New(m[2], m[6], m[10], m[14]);
    out->r[3] = FVec4_New(m[3], m[7], m[11], m[15]);
}

static void bind_tex_handle(uint32_t tex_handle) {
    if (tex_handle == g_lastTex) return;
    if (tex_handle >= UI_TEX_HANDLE_BASE && tex_handle < UI_TEX_HANDLE_BASE + MAX_UI_TEXTURES) {
        uint32_t idx = tex_handle - UI_TEX_HANDLE_BASE;
        if (g_uiTexUsed[idx]) {
            C3D_TexBind(0, &g_uiTexPool[idx]);
        } else {
            C3D_TexBind(0, &g_whiteTex);
        }
    } else if (tex_handle >= 1 && tex_handle <= MAX_PICA_TEXTURES && g_texUsed[tex_handle - 1]) {
        C3D_TexBind(0, &g_texPool[tex_handle - 1]);
    } else {
        C3D_TexBind(0, &g_whiteTex);
    }
    g_lastTex = tex_handle;
}

void bw3ds_init(void) {
    if (g_inited) return;
    g_inited = true;

    osSetSpeedupEnable(true);
    APT_SetAppCpuTimeLimit(30);
    gfxInitDefault();
    gfxSet3D(true);
    romfsInit();

    C3D_Init(C3D_DEFAULT_CMDBUF_SIZE * 4);

    g_targetLeft   = C3D_RenderTargetCreate(240, 400, GPU_RB_RGBA8, GPU_RB_DEPTH24_STENCIL8);
    g_targetRight  = C3D_RenderTargetCreate(240, 400, GPU_RB_RGBA8, GPU_RB_DEPTH24_STENCIL8);
    g_targetBottom = C3D_RenderTargetCreate(240, 320, GPU_RB_RGBA8, GPU_RB_DEPTH16);
    C3D_RenderTargetSetOutput(g_targetLeft,   GFX_TOP,    GFX_LEFT,  DISPLAY_TRANSFER_FLAGS);
    C3D_RenderTargetSetOutput(g_targetRight,  GFX_TOP,    GFX_RIGHT, DISPLAY_TRANSFER_FLAGS);
    C3D_RenderTargetSetOutput(g_targetBottom, GFX_BOTTOM, GFX_LEFT,  DISPLAY_TRANSFER_FLAGS);

    g_dvlb = DVLB_ParseFile((u32*)vshader_shbin, vshader_shbin_size);
    shaderProgramInit(&g_program);
    shaderProgramSetVsh(&g_program, &g_dvlb->DVLE[0]);
    C3D_BindProgram(&g_program);
    C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_ALL);
    C3D_CullFace(GPU_CULL_BACK_CCW);

    g_uLoc_proj         = shaderInstanceGetUniformLocation(g_program.vertexShader, "projection");
    g_uLoc_modelView    = shaderInstanceGetUniformLocation(g_program.vertexShader, "modelView");
    g_uLoc_lightDir     = shaderInstanceGetUniformLocation(g_program.vertexShader, "lightDir");
    g_uLoc_materialTint = shaderInstanceGetUniformLocation(g_program.vertexShader, "materialTint");
    g_uLoc_uvScaleBias  = shaderInstanceGetUniformLocation(g_program.vertexShader, "uvScaleBias");
    g_uLoc_lightParams  = shaderInstanceGetUniformLocation(g_program.vertexShader, "lightParams");
    g_uLoc_rimColor     = shaderInstanceGetUniformLocation(g_program.vertexShader, "rimColor");

    C3D_AttrInfo* attrInfo = C3D_GetAttrInfo();
    AttrInfo_Init(attrInfo);
    AttrInfo_AddLoader(attrInfo, 0, GPU_FLOAT, 3);         /* v0: pos  (12B) */
    AttrInfo_AddLoader(attrInfo, 1, GPU_FLOAT, 2);         /* v1: uv   ( 8B) */
    AttrInfo_AddLoader(attrInfo, 2, GPU_UNSIGNED_BYTE, 4); /* v2: rgba ( 4B) */
    AttrInfo_AddLoader(attrInfo, 3, GPU_BYTE, 4);          /* v3: nrm  ( 4B) -> total 28B */

    C3D_TexInit(&g_whiteTex, 8, 8, GPU_RGB565);
    memset(g_whiteTex.data, 0xFF, 8 * 8 * 2);
    GSPGPU_FlushDataCache(g_whiteTex.data, 8 * 8 * 2);
    memset(g_texUsed, 0, sizeof(g_texUsed));
    memset(g_uiTexUsed, 0, sizeof(g_uiTexUsed));

    /* Allocate double-buffered 2D UI quad VBOs + shared static quad IBO */
    g_uiVbo[0] = (Bw3dsVert*)linearAlloc(UI_MAX_VERTS * sizeof(Bw3dsVert));
    g_uiVbo[1] = (Bw3dsVert*)linearAlloc(UI_MAX_VERTS * sizeof(Bw3dsVert));
    g_uiIbo    = (uint16_t*)linearAlloc(UI_MAX_INDICES * sizeof(uint16_t));
    if (g_uiIbo) {
        for (uint32_t q = 0; q < UI_MAX_QUADS; ++q) {
            uint16_t v = (uint16_t)(q * 4);
            g_uiIbo[q * 6 + 0] = v + 0;
            g_uiIbo[q * 6 + 1] = v + 1;
            g_uiIbo[q * 6 + 2] = v + 2;
            g_uiIbo[q * 6 + 3] = v + 0;
            g_uiIbo[q * 6 + 4] = v + 2;
            g_uiIbo[q * 6 + 5] = v + 3;
        }
        GSPGPU_FlushDataCache(g_uiIbo, UI_MAX_INDICES * sizeof(uint16_t));
    }

    /* Initialize hardware audio on the main thread:
     * 1) Try NDSP first (uses sdmc:/3ds/dspfirm.cdc when present).
     * 2) Automatically fall back to CSND stereo PCM16 DMA (works in Azahar & 3DS with ZERO dspfirm.cdc!). */
    if (R_SUCCEEDED(ndspInit())) {
        g_audioPcm = (int16_t*)linearAlloc(AUDIO_SLOTS * AUDIO_MAX_FRAMES * 2 * sizeof(int16_t));
        if (g_audioPcm) {
            memset(g_audioPcm, 0, AUDIO_SLOTS * AUDIO_MAX_FRAMES * 2 * sizeof(int16_t));
            memset(g_audioBufs, 0, sizeof(g_audioBufs));
            for (int i = 0; i < AUDIO_SLOTS; ++i) {
                g_audioBufs[i].status = NDSP_WBUF_FREE;
            }
            g_ndspReady = true;
            g_audioBackend = 1;
        } else {
            ndspExit();
        }
    }
    if (!g_ndspReady && R_SUCCEEDED(csndInit())) {
        g_csndRingL = (int16_t*)linearAlloc(CSND_RING_FRAMES * sizeof(int16_t));
        g_csndRingR = (int16_t*)linearAlloc(CSND_RING_FRAMES * sizeof(int16_t));
        if (g_csndRingL && g_csndRingR) {
            memset(g_csndRingL, 0, CSND_RING_FRAMES * sizeof(int16_t));
            memset(g_csndRingR, 0, CSND_RING_FRAMES * sizeof(int16_t));
            memset(g_csndSlotEnd, 0, sizeof(g_csndSlotEnd));
            GSPGPU_FlushDataCache(g_csndRingL, CSND_RING_FRAMES * sizeof(int16_t));
            GSPGPU_FlushDataCache(g_csndRingR, CSND_RING_FRAMES * sizeof(int16_t));
            g_csndReady = true;
            g_audioBackend = 2;
        } else {
            if (g_csndRingL) { linearFree(g_csndRingL); g_csndRingL = NULL; }
            if (g_csndRingR) { linearFree(g_csndRingR); g_csndRingR = NULL; }
            csndExit();
        }
    }
}

void bw3ds_audio_fini(void);

void bw3ds_fini(void) {
    if (!g_inited) return;
    bw3ds_audio_fini();
    C3D_FrameSync();
    for (int i = 0; i < MAX_PICA_TEXTURES; ++i) {
        if (g_texUsed[i]) {
            C3D_TexDelete(&g_texPool[i]);
            g_texUsed[i] = 0;
        }
    }
    for (int i = 0; i < MAX_UI_TEXTURES; ++i) {
        if (g_uiTexUsed[i]) {
            C3D_TexDelete(&g_uiTexPool[i]);
            g_uiTexUsed[i] = 0;
        }
    }
    if (g_uiVbo[0]) { linearFree(g_uiVbo[0]); g_uiVbo[0] = NULL; }
    if (g_uiVbo[1]) { linearFree(g_uiVbo[1]); g_uiVbo[1] = NULL; }
    if (g_uiIbo)    { linearFree(g_uiIbo);    g_uiIbo = NULL; }
    C3D_TexDelete(&g_whiteTex);
    shaderProgramFree(&g_program);
    DVLB_Free(g_dvlb);
    C3D_Fini();
    romfsExit();
    gfxExit();
    g_inited = false;
}

uint8_t bw3ds_apt_main_loop(void) {
    return aptMainLoop() ? 1 : 0;
}

uint64_t bw3ds_system_tick(void) {
    return svcGetSystemTick();
}

void bw3ds_poll_input(Bw3dsInput* out) {
    hidScanInput();
    circlePosition cpad, cstick;
    hidCircleRead(&cpad);
    hidCstickRead(&cstick);
    touchPosition touch;
    u32 held = hidKeysHeld();
    bool touching = (held & KEY_TOUCH) != 0;
    if (touching) hidTouchRead(&touch);
    else { touch.px = 0; touch.py = 0; }

    out->k_down    = hidKeysDown();
    out->k_held    = held;
    out->k_up      = hidKeysUp();
    out->cpad_x    = cpad.dx;
    out->cpad_y    = cpad.dy;
    out->cstick_x  = cstick.dx;
    out->cstick_y  = cstick.dy;
    out->touch_x   = touch.px;
    out->touch_y   = touch.py;
    out->touching  = touching ? 1 : 0;
    out->slider_3d = osGet3DSliderState();
}

void bw3ds_ram_free(uint32_t* app_free_mb, uint32_t* lin_free_mb) {
    if (app_free_mb) {
        s64 f = osGetMemRegionFree(MEMREGION_APPLICATION);
        *app_free_mb = (f > 0 && f < (s64)(256 * 1024 * 1024)) ? (uint32_t)(f / (1024 * 1024)) : 0;
    }
    if (lin_free_mb) *lin_free_mb = linearSpaceFree() / (1024 * 1024);
}

void bw3ds_debug_log(const char* text) {
    if (!text) return;
    svcOutputDebugString(text, (s32)strlen(text));
}

/* Shared Morton-swizzled texture upload helper */
static bool upload_tex_morton(
    C3D_Tex* tex,
    const uint8_t* rgba,
    uint32_t width,
    uint32_t height,
    uint32_t max_dim,
    int wrap_u_repeat,
    int wrap_v_repeat,
    int flip_y,
    int linear_filter,
    int force_rgba4
) {
    uint32_t tw = clamp_pow2_dim(width, max_dim);
    uint32_t th = clamp_pow2_dim(height, max_dim);

    bool has_alpha = (force_rgba4 != 0);
    if (!has_alpha) {
        uint32_t total_src = width * height;
        uint32_t step = total_src > 1024 ? (total_src / 512) : 1;
        for (uint32_t p = 0; p < total_src; p += step) {
            if (rgba[p * 4 + 3] < 248) {
                has_alpha = true;
                break;
            }
        }
    }

    GPU_TEXCOLOR fmt = has_alpha ? GPU_RGBA4 : GPU_RGB565;
    if (!C3D_TexInit(tex, (u16)tw, (u16)th, fmt)) {
        return false;
    }
    GPU_TEXTURE_FILTER_PARAM filt = linear_filter ? GPU_LINEAR : GPU_NEAREST;
    C3D_TexSetFilter(tex, filt, filt);
    C3D_TexSetWrap(
        tex,
        wrap_u_repeat ? GPU_REPEAT : GPU_CLAMP_TO_EDGE,
        wrap_v_repeat ? GPU_REPEAT : GPU_CLAMP_TO_EDGE
    );

    uint16_t* dst = (uint16_t*)tex->data;
    uint32_t tiles_x = tw / 8;
    uint32_t tiles_y = th / 8;
    bool exact = (width == tw && height == th);

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t tile_base = (ty * tiles_x + tx) * 64;
            for (uint32_t py = 0; py < 8; ++py) {
                uint32_t dy = ty * 8 + py;
                uint32_t mapped_dy = flip_y ? (th - 1 - dy) : dy;
                uint32_t sy = exact ? mapped_dy : ((mapped_dy * height) / th);
                if (sy >= height) sy = height - 1;
                uint32_t row_off = sy * width;
                for (uint32_t px = 0; px < 8; ++px) {
                    uint32_t dx = tx * 8 + px;
                    uint32_t sx = exact ? dx : ((dx * width) / tw);
                    if (sx >= width) sx = width - 1;
                    uint32_t idx = (row_off + sx) * 4;
                    uint16_t texel;
                    if (has_alpha) {
                        uint16_t r = (uint16_t)(rgba[idx + 0] >> 4);
                        uint16_t g = (uint16_t)(rgba[idx + 1] >> 4);
                        uint16_t b = (uint16_t)(rgba[idx + 2] >> 4);
                        uint16_t a = (uint16_t)(rgba[idx + 3] >> 4);
                        texel = (uint16_t)((r << 12) | (g << 8) | (b << 4) | a);
                    } else {
                        uint16_t r = (uint16_t)(rgba[idx + 0] >> 3);
                        uint16_t g = (uint16_t)(rgba[idx + 1] >> 2);
                        uint16_t b = (uint16_t)(rgba[idx + 2] >> 3);
                        texel = (uint16_t)((r << 11) | (g << 5) | b);
                    }
                    dst[tile_base + morton_8x8(px, py)] = texel;
                }
            }
        }
    }
    GSPGPU_FlushDataCache(dst, tw * th * 2);
    return true;
}

/* Level 3D texture upload (single Y-flip matching OpenGL/NIF row-0 == v=0 -> PICA200 dy=0 top) */
uint32_t bw3ds_tex_create_rgba8(
    const uint8_t* rgba,
    uint32_t width,
    uint32_t height,
    uint32_t max_dim,
    int wrap_u_repeat,
    int wrap_v_repeat
) {
    if (!rgba || width == 0 || height == 0) return 0;
    if (max_dim != 32 && max_dim != 64 && max_dim != 128) max_dim = 64;

    int slot = -1;
    for (int i = 0; i < MAX_PICA_TEXTURES; ++i) {
        if (!g_texUsed[i]) { slot = i; break; }
    }
    if (slot < 0) return 0;

    if (!upload_tex_morton(&g_texPool[slot], rgba, width, height, max_dim, wrap_u_repeat, wrap_v_repeat, 1, 1, 0)) {
        return 0;
    }
    g_texUsed[slot] = 1;
    return (uint32_t)(slot + 1);
}

/* Pre-swizzled PICA200 texture upload (BW3T cache: zero GX decode, zero downscale, zero swizzle!) */
uint32_t bw3ds_tex_create_preswizzled(
    const uint8_t* tiled_data,
    uint32_t byte_len,
    uint32_t tw,
    uint32_t th,
    int is_rgba4,
    int wrap_u_repeat,
    int wrap_v_repeat
) {
    if (!tiled_data || tw < 8 || th < 8 || byte_len < tw * th * 2) return 0;
    int slot = -1;
    for (int i = 0; i < MAX_PICA_TEXTURES; ++i) {
        if (!g_texUsed[i]) { slot = i; break; }
    }
    if (slot < 0) return 0;

    GPU_TEXCOLOR fmt = is_rgba4 ? GPU_RGBA4 : GPU_RGB565;
    uint32_t bytes = tw * th * 2;
    /* Place hot pre-swizzled textures directly into ultra-fast 3DS VRAM (keeping >= 768 KB headroom!)
     * ONLY when outside C3D_FrameBegin/End (where C3D_TexUpload -> C3D_SyncTextureCopy is synchronous
     * before linearFree(tmp)); mid-frame lazy uploads go directly to Linear FCRAM with zero stall. */
    bool in_vram = false;
    if (!g_inFrame && vramSpaceFree() > bytes + (768u * 1024u)) {
        if (C3D_TexInitVRAM(&g_texPool[slot], (u16)tw, (u16)th, fmt)) {
            void* tmp = linearAlloc(bytes);
            if (tmp) {
                memcpy(tmp, tiled_data, bytes);
                GSPGPU_FlushDataCache(tmp, bytes);
                C3D_TexUpload(&g_texPool[slot], tmp);
                linearFree(tmp);
                in_vram = true;
            } else {
                C3D_TexDelete(&g_texPool[slot]);
            }
        }
    }
    if (!in_vram) {
        if (!C3D_TexInit(&g_texPool[slot], (u16)tw, (u16)th, fmt)) {
            return 0;
        }
        memcpy(g_texPool[slot].data, tiled_data, bytes);
        GSPGPU_FlushDataCache(g_texPool[slot].data, bytes);
    }
    C3D_TexSetFilter(&g_texPool[slot], GPU_LINEAR, GPU_LINEAR);
    C3D_TexSetWrap(
        &g_texPool[slot],
        wrap_u_repeat ? GPU_REPEAT : GPU_CLAMP_TO_EDGE,
        wrap_v_repeat ? GPU_REPEAT : GPU_CLAMP_TO_EDGE
    );
    g_texUsed[slot] = 1;
    return (uint32_t)(slot + 1);
}

/* Resident 2D UI texture upload (NOT freed by bw3ds_tex_free_all; row-0 == top == v=1.0) */
uint32_t bw3ds_ui_tex_create_rgba8(
    const uint8_t* rgba,
    uint32_t width,
    uint32_t height,
    uint32_t max_dim,
    int linear_filter,
    int force_rgba4
) {
    if (!rgba || width == 0 || height == 0) return 0;
    if (max_dim < 16 || max_dim > 256) max_dim = 128;

    int slot = -1;
    for (int i = 0; i < MAX_UI_TEXTURES; ++i) {
        if (!g_uiTexUsed[i]) { slot = i; break; }
    }
    if (slot < 0) return 0;

    if (!upload_tex_morton(&g_uiTexPool[slot], rgba, width, height, max_dim, 0, 0, 0, linear_filter, force_rgba4)) {
        return 0;
    }
    g_uiTexUsed[slot] = 1;
    return UI_TEX_HANDLE_BASE + (uint32_t)slot;
}

void bw3ds_tex_free_all(void) {
    C3D_FrameSync();
    for (int i = 0; i < MAX_PICA_TEXTURES; ++i) {
        if (g_texUsed[i]) {
            C3D_TexDelete(&g_texPool[i]);
            g_texUsed[i] = 0;
        }
    }
}

void* bw3ds_linear_alloc(uint32_t bytes) {
    if (bytes == 0) return NULL;
    return linearAlloc(bytes);
}

void bw3ds_linear_free(void* ptr) {
    if (ptr) linearFree(ptr);
}

void bw3ds_flush_cache(const void* ptr, uint32_t bytes) {
    if (ptr && bytes > 0) GSPGPU_FlushDataCache((void*)ptr, bytes);
}

void bw3ds_frame_sync(void) {
    C3D_FrameSync();
}

void bw3ds_frame_begin(void) {
    C3D_FrameBegin(C3D_FRAME_SYNCDRAW);
    g_inFrame = true;
    g_uiBufIdx ^= 1;
    g_uiVertCursor = 0;
    g_uiBatchStartQuad = 0;
    g_uiBatchQuads = 0;
    g_uiBatchTex = 0;
}

/*
 * mode -1: Skybox (depth test OFF, depth write OFF, blend OFF — avoids mid-frame GX depth clear race!)
 * mode  0: Opaque (depth write ON, alpha test OFF, blend OFF)
 * mode  1: Alpha-cutout (depth write ON, alpha test > alpha_ref, blend OFF)
 * mode  2: Alpha-blended FX (depth write OFF, alpha test > 4, SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
 * mode  3: Additive FX (depth write OFF, alpha test OFF, SRC_ALPHA / ONE)
 * mode  4: Alpha-blended solid/wall (depth write ON, alpha test > alpha_ref, SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
 */
void bw3ds_set_blend_mode(int mode, uint8_t alpha_ref) {
    if (mode == g_lastBlend && ((mode != 1 && mode != 4) || alpha_ref == g_lastAlphaRef)) {
        return;
    }
    g_lastBlend = mode;
    g_lastAlphaRef = alpha_ref;
    if (mode == -1) {
        C3D_DepthTest(false, GPU_ALWAYS, GPU_WRITE_COLOR);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_ONE, GPU_ZERO, GPU_ONE, GPU_ZERO);
        C3D_AlphaTest(false, GPU_ALWAYS, 0);
    } else if (mode == 0) {
        C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_ALL);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_ONE, GPU_ZERO, GPU_ONE, GPU_ZERO);
        C3D_AlphaTest(false, GPU_ALWAYS, 0);
    } else if (mode == 1) {
        C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_ALL);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_ONE, GPU_ZERO, GPU_ONE, GPU_ZERO);
        C3D_AlphaTest(true, GPU_GREATER, alpha_ref);
    } else if (mode == 2) {
        C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_COLOR);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA);
        C3D_AlphaTest(true, GPU_GREATER, 0x04);
    } else if (mode == 4) {
        C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_ALL);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA);
        C3D_AlphaTest(true, GPU_GREATER, alpha_ref);
    } else {
        C3D_DepthTest(true, GPU_GEQUAL, GPU_WRITE_COLOR);
        C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_SRC_ALPHA, GPU_ONE, GPU_SRC_ALPHA, GPU_ONE);
        C3D_AlphaTest(false, GPU_ALWAYS, 0);
    }
}

void bw3ds_set_cull_mode(int cull_mode) {
    if (cull_mode == g_lastCull) return;
    g_lastCull = cull_mode;
    if (cull_mode == 2) {
        C3D_CullFace(GPU_CULL_BACK_CCW);
    } else if (cull_mode == 1) {
        C3D_CullFace(GPU_CULL_FRONT_CCW);
    } else {
        C3D_CullFace(GPU_CULL_NONE);
    }
}

void bw3ds_set_projection(float fov_deg, float near_z, float far_z, float iod) {
    C3D_Mtx proj;
    Mtx_PerspStereoTilt(&proj, C3D_AngleFromDegrees(fov_deg), C3D_AspectRatioTop, near_z, far_z, iod, 3.0f, false);
    C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_proj, &proj);
}

void bw3ds_set_fog(int enable, uint32_t rgba, float density) {
    if (!enable || density <= 0.0001f) {
        if (g_fogActive) {
            C3D_FogGasMode(GPU_NO_FOG, GPU_PLAIN_DENSITY, false);
            g_fogActive = false;
        }
        return;
    }
    if (density != g_fogLutDensity) {
        /* Custom 128-entry PICA200 distance fog table: 100% clear foreground (< 22u),
         * smooth atmospheric Wasteland mist from 22u -> 125u (hides horizon cleanly, zero expf link dep!). */
        float data[128];
        float near_z = 0.35f;
        float far_z  = 350.0f;
        float fog_start = 22.0f;
        float fog_span  = (density > 0.008f) ? 80.0f : 108.0f;
        for (int i = 0; i < 128; ++i) {
            float t = (float)i / 127.0f; /* normalized depth-buffer value [0..1] */
            /* PICA200 perspective depth z = (near * far) / (far - t * (far - near)) */
            float denom = far_z - t * (far_z - near_z);
            float z = (denom > 1e-4f) ? ((near_z * far_z) / denom) : far_z;
            float f = 1.0f;
            if (z > fog_start) {
                float u = (z - fog_start) / fog_span;
                if (u > 1.0f) u = 1.0f;
                /* Smooth cubic atmospheric falloff: 1.0 (clear) -> 0.22 (misty horizon) */
                float s = u * u * (3.0f - 2.0f * u);
                f = 1.0f - 0.78f * s;
            }
            data[i] = f;
        }
        FogLut_FromArray(&g_fogLut, data);
        g_fogLutDensity = density;
    }
    uint32_t r = (rgba >> 24) & 0xFFu;
    uint32_t g = (rgba >> 16) & 0xFFu;
    uint32_t b = (rgba >> 8)  & 0xFFu;
    uint32_t bgr = r | (g << 8) | (b << 16);
    if (!g_fogActive || bgr != g_fogColor) {
        C3D_FogGasMode(GPU_FOG, GPU_PLAIN_DENSITY, false);
        C3D_FogColor(bgr);
        C3D_FogLutBind(&g_fogLut);
        g_fogColor = bgr;
        g_fogActive = true;
    }
}

void bw3ds_set_rim(float r, float g, float b, float shadow_lift) {
    if (r != g_lastRimCol[0] || g != g_lastRimCol[1] || b != g_lastRimCol[2] || shadow_lift != g_lastRimCol[3]) {
        C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_rimColor, r, g, b, shadow_lift);
        g_lastRimCol[0] = r; g_lastRimCol[1] = g; g_lastRimCol[2] = b; g_lastRimCol[3] = shadow_lift;
    }
}

static inline void set_tev_normal(void) {
    if (g_tevOutline) {
        C3D_TexEnv* env = C3D_GetTexEnv(0);
        C3D_TexEnvInit(env);
        C3D_TexEnvSrc(env, C3D_Both, GPU_TEXTURE0, GPU_PRIMARY_COLOR, 0);
        C3D_TexEnvFunc(env, C3D_Both, GPU_MODULATE);
        g_tevOutline = false;
    }
}

static inline void set_tev_outline(uint32_t rgba) {
    uint32_t r = (rgba >> 24) & 0xFFu;
    uint32_t g = (rgba >> 16) & 0xFFu;
    uint32_t b = (rgba >> 8)  & 0xFFu;
    uint32_t a = rgba & 0xFFu;
    uint32_t abgr = r | (g << 8) | (b << 16) | (a << 24);
    if (!g_tevOutline || abgr != g_lastOutlineColor) {
        C3D_TexEnv* env = C3D_GetTexEnv(0);
        C3D_TexEnvInit(env);
        C3D_TexEnvSrc(env, C3D_Both, GPU_CONSTANT, 0, 0);
        C3D_TexEnvFunc(env, C3D_Both, GPU_REPLACE);
        C3D_TexEnvColor(env, abgr);
        g_tevOutline = true;
        g_lastOutlineColor = abgr;
    }
}

void bw3ds_begin_eye(int eye_idx, uint32_t clear_rgba, float fov_deg, float near_z, float far_z, float iod, const float* view_col_major_16) {
    g_curTarget = (eye_idx == 0) ? g_targetLeft : g_targetRight;
    C3D_RenderTargetClear(g_curTarget, C3D_CLEAR_ALL, clear_rgba, 0);
    C3D_FrameDrawOn(g_curTarget);

    bw3ds_set_projection(fov_deg, near_z, far_z, iod);
    colmajor_to_c3d_mtx(&g_curView, view_col_major_16);

    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_lightDir, 0.35f, 0.82f, 0.45f, 0.0f);
    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_rimColor, 0.85f, 0.90f, 1.0f, 0.05f);

    C3D_TexEnv* env = C3D_GetTexEnv(0);
    C3D_TexEnvInit(env);
    C3D_TexEnvSrc(env, C3D_Both, GPU_TEXTURE0, GPU_PRIMARY_COLOR, 0);
    C3D_TexEnvFunc(env, C3D_Both, GPU_MODULATE);
    g_tevOutline = false;
    g_fogActive = false;
    C3D_FogGasMode(GPU_NO_FOG, GPU_PLAIN_DENSITY, false);

    /* Reset per-eye state caches */
    g_lastVbo = NULL;
    g_lastTex = 0xFFFFFFFFu;
    g_lastCull = -1;
    g_lastBlend = -99;
    g_lastAlphaRef = 0xFFu;
    g_lastModelIdentity = false;
    g_lastTint[0] = -1.0f;
    g_lastUvSb[0] = -999.0f;
    g_lastLightP[0] = -1.0f; g_lastLightP[1] = -1.0f; g_lastLightP[2] = -1.0f; g_lastLightP[3] = -1.0f;
    g_lastRimCol[0] = 0.85f; g_lastRimCol[1] = 0.90f; g_lastRimCol[2] = 1.0f; g_lastRimCol[3] = 0.05f;

    bw3ds_set_blend_mode(0, 0);
    bw3ds_set_cull_mode(2);
}

void bw3ds_draw_indexed_ex(
    const void* vbo_linear,
    const uint16_t* ibo_linear,
    uint32_t index_count,
    uint32_t tex_handle,
    const float* model_col_major_16,
    const float* tint_rgba_4,
    const float* uv_scale_bias_4,
    float light_amb,
    float light_diff,
    float rim_strength,
    int cull_mode
) {
    if (!vbo_linear || !ibo_linear || index_count < 3) return;

    set_tev_normal();
    bw3ds_set_cull_mode(cull_mode);

    if (model_col_major_16) {
        C3D_Mtx model, mv;
        colmajor_to_c3d_mtx(&model, model_col_major_16);
        Mtx_Multiply(&mv, &g_curView, &model);
        C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_modelView, &mv);
        g_lastModelIdentity = false;
    } else if (!g_lastModelIdentity) {
        C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_modelView, &g_curView);
        g_lastModelIdentity = true;
    }

    if (vbo_linear != g_lastVbo) {
        C3D_BufInfo* bufInfo = C3D_GetBufInfo();
        BufInfo_Init(bufInfo);
        BufInfo_Add(bufInfo, vbo_linear, 28, 4, 0x3210);
        g_lastVbo = vbo_linear;
    }

    bind_tex_handle(tex_handle);

    float t0 = tint_rgba_4 ? tint_rgba_4[0] : 1.0f;
    float t1 = tint_rgba_4 ? tint_rgba_4[1] : 1.0f;
    float t2 = tint_rgba_4 ? tint_rgba_4[2] : 1.0f;
    float t3 = tint_rgba_4 ? tint_rgba_4[3] : 1.0f;
    if (t0 != g_lastTint[0] || t1 != g_lastTint[1] || t2 != g_lastTint[2] || t3 != g_lastTint[3]) {
        C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_materialTint, t0, t1, t2, t3);
        g_lastTint[0] = t0; g_lastTint[1] = t1; g_lastTint[2] = t2; g_lastTint[3] = t3;
    }

    float u0 = uv_scale_bias_4 ? uv_scale_bias_4[0] : 1.0f;
    float u1 = uv_scale_bias_4 ? uv_scale_bias_4[1] : 1.0f;
    float u2 = uv_scale_bias_4 ? uv_scale_bias_4[2] : 0.0f;
    float u3 = uv_scale_bias_4 ? uv_scale_bias_4[3] : 0.0f;
    if (u0 != g_lastUvSb[0] || u1 != g_lastUvSb[1] || u2 != g_lastUvSb[2] || u3 != g_lastUvSb[3]) {
        C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_uvScaleBias, u0, u1, u2, u3);
        g_lastUvSb[0] = u0; g_lastUvSb[1] = u1; g_lastUvSb[2] = u2; g_lastUvSb[3] = u3;
    }

    if (light_amb != g_lastLightP[0] || light_diff != g_lastLightP[1] || rim_strength != g_lastLightP[2] || 0.0f != g_lastLightP[3]) {
        C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_lightParams, light_amb, light_diff, rim_strength, 0.0f);
        g_lastLightP[0] = light_amb; g_lastLightP[1] = light_diff; g_lastLightP[2] = rim_strength; g_lastLightP[3] = 0.0f;
    }

    C3D_DrawElements(GPU_TRIANGLES, (int)index_count, C3D_UNSIGNED_SHORT, ibo_linear);
}

void bw3ds_draw_indexed(
    const void* vbo_linear,
    const uint16_t* ibo_linear,
    uint32_t index_count,
    uint32_t tex_handle,
    const float* model_col_major_16,
    const float* tint_rgba_4,
    const float* uv_scale_bias_4,
    float light_amb,
    float light_diff,
    int cull_mode
) {
    bw3ds_draw_indexed_ex(
        vbo_linear, ibo_linear, index_count, tex_handle, model_col_major_16,
        tint_rgba_4, uv_scale_bias_4, light_amb, light_diff, 0.0f, cull_mode
    );
}

/* Smash 3DS / Zelda 3D inverted-hull ink silhouette pass (zero texture fetch, distance-compensated!) */
void bw3ds_draw_outline(
    const void* vbo_linear,
    const uint16_t* ibo_linear,
    uint32_t index_count,
    const float* model_col_major_16,
    float extrude_thickness,
    uint32_t ink_rgba,
    int front_cull_mode
) {
    if (!vbo_linear || !ibo_linear || index_count < 3 || extrude_thickness <= 0.0001f) return;

    set_tev_outline(ink_rgba);
    bw3ds_set_cull_mode(front_cull_mode);

    if (model_col_major_16) {
        C3D_Mtx model, mv;
        colmajor_to_c3d_mtx(&model, model_col_major_16);
        Mtx_Multiply(&mv, &g_curView, &model);
        C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_modelView, &mv);
        g_lastModelIdentity = false;
    } else if (!g_lastModelIdentity) {
        C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_modelView, &g_curView);
        g_lastModelIdentity = true;
    }

    if (vbo_linear != g_lastVbo) {
        C3D_BufInfo* bufInfo = C3D_GetBufInfo();
        BufInfo_Init(bufInfo);
        BufInfo_Add(bufInfo, vbo_linear, 28, 4, 0x3210);
        g_lastVbo = vbo_linear;
    }

    if (1.0f != g_lastLightP[0] || 0.0f != g_lastLightP[1] || 0.0f != g_lastLightP[2] || extrude_thickness != g_lastLightP[3]) {
        C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_lightParams, 1.0f, 0.0f, 0.0f, extrude_thickness);
        g_lastLightP[0] = 1.0f; g_lastLightP[1] = 0.0f; g_lastLightP[2] = 0.0f; g_lastLightP[3] = extrude_thickness;
    }

    C3D_DrawElements(GPU_TRIANGLES, (int)index_count, C3D_UNSIGNED_SHORT, ibo_linear);
}

/* ── Lightweight PICA200 2D UI Batcher (Top 400x240 & Bottom 320x240) ─────────── */

void bw3ds_ui_flush(void) {
    if (g_uiBatchQuads == 0) return;
    Bw3dsVert* vbo = g_uiVbo[g_uiBufIdx];
    if (!vbo || !g_uiIbo) {
        g_uiBatchQuads = 0;
        return;
    }
    uint32_t first_vert = g_uiBatchStartQuad * 4;
    uint32_t vert_count = g_uiBatchQuads * 4;
    GSPGPU_FlushDataCache(vbo + first_vert, vert_count * sizeof(Bw3dsVert));

    if ((const void*)vbo != g_lastVbo) {
        C3D_BufInfo* bufInfo = C3D_GetBufInfo();
        BufInfo_Init(bufInfo);
        BufInfo_Add(bufInfo, vbo, 28, 4, 0x3210);
        g_lastVbo = (const void*)vbo;
    }
    bind_tex_handle(g_uiBatchTex);
    C3D_DrawElements(
        GPU_TRIANGLES,
        (int)(g_uiBatchQuads * 6),
        C3D_UNSIGNED_SHORT,
        g_uiIbo + (g_uiBatchStartQuad * 6)
    );
    g_uiBatchStartQuad += g_uiBatchQuads;
    g_uiBatchQuads = 0;
}

/*
 * screen_id: 0 = Top Left (400x240), 1 = Top Right (400x240), 2 = Bottom (320x240)
 * do_clear:  1 = clear color+depth first, 0 = draw 2D overlay on top of existing 3D scene
 */
void bw3ds_ui_begin_screen(int screen_id, int do_clear, uint32_t clear_rgba) {
    bw3ds_ui_flush();
    float w = 400.0f;
    if (screen_id == 2) {
        g_curTarget = g_targetBottom;
        w = 320.0f;
    } else if (screen_id == 1) {
        g_curTarget = g_targetRight;
    } else {
        g_curTarget = g_targetLeft;
    }
    if (do_clear) {
        C3D_RenderTargetClear(g_curTarget, C3D_CLEAR_ALL, clear_rgba, 0);
    }
    C3D_FrameDrawOn(g_curTarget);

    C3D_Mtx ortho, ident;
    Mtx_OrthoTilt(&ortho, 0.0f, w, 240.0f, 0.0f, -1.0f, 1.0f, false);
    Mtx_Identity(&ident);
    C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_proj, &ortho);
    C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, g_uLoc_modelView, &ident);
    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_materialTint, 1.0f, 1.0f, 1.0f, 1.0f);
    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_uvScaleBias,  1.0f, 1.0f, 0.0f, 0.0f);
    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_lightParams,  1.0f, 0.0f, 0.0f, 0.0f);
    C3D_FVUnifSet(GPU_VERTEX_SHADER, g_uLoc_rimColor,     0.0f, 0.0f, 0.0f, 0.0f);

    C3D_TexEnv* env = C3D_GetTexEnv(0);
    C3D_TexEnvInit(env);
    C3D_TexEnvSrc(env, C3D_Both, GPU_TEXTURE0, GPU_PRIMARY_COLOR, 0);
    C3D_TexEnvFunc(env, C3D_Both, GPU_MODULATE);
    g_tevOutline = false;
    g_fogActive = false;
    C3D_FogGasMode(GPU_NO_FOG, GPU_PLAIN_DENSITY, false);

    C3D_DepthTest(false, GPU_ALWAYS, GPU_WRITE_COLOR);
    C3D_CullFace(GPU_CULL_NONE);
    C3D_AlphaBlend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA);
    C3D_AlphaTest(false, GPU_ALWAYS, 0);

    g_lastVbo = NULL;
    g_lastTex = 0xFFFFFFFFu;
    g_lastCull = 0;
    g_lastBlend = -99;
    g_lastModelIdentity = false;
    g_lastTint[0] = 1.0f; g_lastTint[1] = 1.0f; g_lastTint[2] = 1.0f; g_lastTint[3] = 1.0f;
    g_lastUvSb[0] = 1.0f; g_lastUvSb[1] = 1.0f; g_lastUvSb[2] = 0.0f; g_lastUvSb[3] = 0.0f;
    g_lastLightP[0] = 1.0f; g_lastLightP[1] = 0.0f; g_lastLightP[2] = 0.0f; g_lastLightP[3] = 0.0f;
    g_lastRimCol[0] = 0.0f; g_lastRimCol[1] = 0.0f; g_lastRimCol[2] = 0.0f; g_lastRimCol[3] = 0.0f;
}

/*
 * Emit one textured or solid-colored 2D quad in top-left pixel coordinates:
 * (u0, v0) = top-left of texture (0,0), (u1, v1) = bottom-right (1,1).
 * rgba_u32 = 0xRRGGBBAA.
 */
void bw3ds_ui_quad(
    float x, float y, float w, float h,
    float u0, float v0, float u1, float v1,
    uint32_t tex_handle,
    uint32_t rgba_u32
) {
    Bw3dsVert* vbo = g_uiVbo[g_uiBufIdx];
    if (!vbo || w <= 0.0f || h <= 0.0f) return;

    if (g_uiBatchQuads > 0 && tex_handle != g_uiBatchTex) {
        bw3ds_ui_flush();
    }
    if (g_uiBatchStartQuad + g_uiBatchQuads >= UI_MAX_QUADS) {
        bw3ds_ui_flush();
        if (g_uiBatchStartQuad >= UI_MAX_QUADS) return;
    }

    if (g_uiBatchQuads == 0) {
        g_uiBatchTex = tex_handle;
    }

    uint32_t q = g_uiBatchStartQuad + g_uiBatchQuads;
    Bw3dsVert* v = vbo + q * 4;
    uint8_t r = (uint8_t)((rgba_u32 >> 24) & 0xFFu);
    uint8_t g = (uint8_t)((rgba_u32 >> 16) & 0xFFu);
    uint8_t b = (uint8_t)((rgba_u32 >> 8)  & 0xFFu);
    uint8_t a = (uint8_t)(rgba_u32 & 0xFFu);

    /* UI textures uploaded with flip_y=0 -> row 0 (top) is v=1.0, row H-1 (bottom) is v=0.0 */
    float tv0 = 1.0f - v0;
    float tv1 = 1.0f - v1;

    v[0].pos[0] = x;     v[0].pos[1] = y;     v[0].pos[2] = 0.0f; v[0].uv[0] = u0; v[0].uv[1] = tv0;
    v[1].pos[0] = x + w; v[1].pos[1] = y;     v[1].pos[2] = 0.0f; v[1].uv[0] = u1; v[1].uv[1] = tv0;
    v[2].pos[0] = x + w; v[2].pos[1] = y + h; v[2].pos[2] = 0.0f; v[2].uv[0] = u1; v[2].uv[1] = tv1;
    v[3].pos[0] = x;     v[3].pos[1] = y + h; v[3].pos[2] = 0.0f; v[3].uv[0] = u0; v[3].uv[1] = tv1;
    for (int i = 0; i < 4; ++i) {
        v[i].rgba[0] = r; v[i].rgba[1] = g; v[i].rgba[2] = b; v[i].rgba[3] = a;
        v[i].nrm[0] = 0;  v[i].nrm[1] = 0;  v[i].nrm[2] = 127; v[i].nrm[3] = 0;
    }

    g_uiBatchQuads++;
    g_uiVertCursor = (q + 1) * 4;
}

void bw3ds_frame_end(void) {
    bw3ds_ui_flush();
    C3D_FrameEnd(0);
    g_inFrame = false;
}

/* ── Framebuffer BMP Dumps (Top 400x240 & Bottom 320x240) ───────────────────── */

static void dump_screen_bmp(gfxScreen_t screen, uint32_t expected_w, uint32_t expected_h, const char* path) {
    if (!path) return;
    C3D_FrameSync();
    gspWaitForVBlank();
    u16 fbw = 0, fbh = 0;
    const uint8_t* fb = gfxGetFramebuffer(screen, GFX_LEFT, &fbw, &fbh);
    if (!fb || fbw != expected_h || fbh != expected_w) return;

    FILE* f = fopen(path, "wb");
    if (!f) return;

    const uint32_t W = expected_w, H = expected_h;
    const uint32_t row_bytes = W * 3;
    const uint32_t img_size = row_bytes * H;
    const uint32_t file_size = 54 + img_size;
    uint8_t hdr[54];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'B'; hdr[1] = 'M';
    hdr[2] = (uint8_t)(file_size & 0xFF);
    hdr[3] = (uint8_t)((file_size >> 8) & 0xFF);
    hdr[4] = (uint8_t)((file_size >> 16) & 0xFF);
    hdr[5] = (uint8_t)((file_size >> 24) & 0xFF);
    hdr[10] = 54;
    hdr[14] = 40;
    hdr[18] = (uint8_t)(W & 0xFF); hdr[19] = (uint8_t)((W >> 8) & 0xFF);
    hdr[22] = (uint8_t)(H & 0xFF); hdr[23] = (uint8_t)((H >> 8) & 0xFF);
    hdr[26] = 1;
    hdr[28] = 24;
    fwrite(hdr, 1, 54, f);

    uint8_t row[400 * 3];
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const uint8_t* px = fb + (x * H + y) * 3;
            row[x * 3 + 0] = px[0];
            row[x * 3 + 1] = px[1];
            row[x * 3 + 2] = px[2];
        }
        fwrite(row, 1, row_bytes, f);
    }
    fclose(f);
}

void bw3ds_dump_top_bmp(const char* path) {
    dump_screen_bmp(GFX_TOP, 400, 240, path);
}

void bw3ds_dump_bottom_bmp(const char* path) {
    dump_screen_bmp(GFX_BOTTOM, 320, 240, path);
}

/* ── Nintendo 3DS Hardware Audio Streaming Backend (NDSP + CSND Fallback) ───── */

int bw3ds_audio_backend_id(void) {
    return g_audioBackend;
}

void bw3ds_audio_silence(void) {
    if (!g_audioInited) return;
    if (g_audioBackend == 2 && g_csndRingL && g_csndRingR) {
        uint32_t ring_bytes = CSND_RING_FRAMES * sizeof(int16_t);
        memset(g_csndRingL, 0, ring_bytes);
        memset(g_csndRingR, 0, ring_bytes);
        GSPGPU_FlushDataCache(g_csndRingL, ring_bytes);
        GSPGPU_FlushDataCache(g_csndRingR, ring_bytes);
    }
}

static inline uint64_t csnd_playhead_frame(void) {
    uint64_t dt = svcGetSystemTick() - g_csndStartTick;
    return (uint64_t)((double)dt * (double)g_csndRate / 268111856.0);
}

int bw3ds_audio_init(uint32_t sample_rate) {
    if (g_audioBackend == 1 && g_ndspReady && g_audioPcm) {
        if (g_audioInited) {
            ndspChnWaveBufClear(0);
        }
        ndspSetOutputMode(NDSP_OUTPUT_STEREO);
        ndspChnReset(0);
        ndspChnSetInterp(0, NDSP_INTERP_LINEAR);
        ndspChnSetRate(0, (float)sample_rate);
        ndspChnSetFormat(0, NDSP_FORMAT_STEREO_PCM16);
        float mix[12];
        memset(mix, 0, sizeof(mix));
        mix[0] = 1.0f;
        mix[1] = 1.0f;
        ndspChnSetMix(0, mix);

        for (int i = 0; i < AUDIO_SLOTS; ++i) {
            g_audioBufs[i].status = NDSP_WBUF_FREE;
        }
        g_audioNextSlot = 0;
        g_audioInited = true;
        return 1;
    }

    if (g_audioBackend == 2 && g_csndReady && g_csndRingL && g_csndRingR) {
        if (g_audioInited) {
            CSND_SetPlayState(8, 0);
            CSND_SetPlayState(9, 0);
            csndExecCmds(true);
        }
        uint32_t ring_bytes = CSND_RING_FRAMES * sizeof(int16_t);
        memset(g_csndRingL, 0, ring_bytes);
        memset(g_csndRingR, 0, ring_bytes);
        memset(g_csndSlotEnd, 0, sizeof(g_csndSlotEnd));
        GSPGPU_FlushDataCache(g_csndRingL, ring_bytes);
        GSPGPU_FlushDataCache(g_csndRingR, ring_bytes);

        g_csndRate = sample_rate > 0 ? sample_rate : 16000;
        g_csndStartTick = svcGetSystemTick();
        g_csndWriteFrame = 768;
        g_csndNextSlot = 0;

        u32 flags = SOUND_REPEAT | SOUND_FORMAT_16BIT;
        csndPlaySound(8, flags, g_csndRate, 1.0f, -1.0f, g_csndRingL, g_csndRingL, ring_bytes);
        csndPlaySound(9, flags, g_csndRate, 1.0f,  1.0f, g_csndRingR, g_csndRingR, ring_bytes);
        g_audioInited = true;
        return 1;
    }

    return 0;
}

void bw3ds_audio_fini(void) {
    if (g_audioBackend == 1) {
        if (g_audioInited) {
            ndspChnWaveBufClear(0);
            g_audioInited = false;
        }
        if (g_ndspReady) {
            ndspExit();
            g_ndspReady = false;
        }
        if (g_audioPcm) {
            linearFree(g_audioPcm);
            g_audioPcm = NULL;
        }
    } else if (g_audioBackend == 2) {
        if (g_audioInited) {
            CSND_SetPlayState(8, 0);
            CSND_SetPlayState(9, 0);
            csndExecCmds(true);
            g_audioInited = false;
        }
        if (g_csndReady) {
            csndExit();
            g_csndReady = false;
        }
        if (g_csndRingL) { linearFree(g_csndRingL); g_csndRingL = NULL; }
        if (g_csndRingR) { linearFree(g_csndRingR); g_csndRingR = NULL; }
    }
    g_audioBackend = 0;
}

int bw3ds_audio_submit(const int16_t* stereo_pcm, uint32_t frames) {
    if (!g_audioInited || !stereo_pcm || frames == 0) return -1;
    if (frames > AUDIO_MAX_FRAMES) frames = AUDIO_MAX_FRAMES;

    if (g_audioBackend == 1 && g_audioPcm) {
        int slot = -1;
        for (int attempt = 0; attempt < AUDIO_SLOTS; ++attempt) {
            int cand = (g_audioNextSlot + attempt) % AUDIO_SLOTS;
            u8 st = g_audioBufs[cand].status;
            if (st == NDSP_WBUF_FREE || st == NDSP_WBUF_DONE) {
                slot = cand;
                g_audioNextSlot = (cand + 1) % AUDIO_SLOTS;
                break;
            }
        }
        if (slot < 0) return -1;

        int16_t* dst = g_audioPcm + (slot * AUDIO_MAX_FRAMES * 2);
        uint32_t bytes = frames * 2 * sizeof(int16_t);
        memcpy(dst, stereo_pcm, bytes);
        DSP_FlushDataCache(dst, bytes);

        memset(&g_audioBufs[slot], 0, sizeof(ndspWaveBuf));
        g_audioBufs[slot].data_vaddr = dst;
        g_audioBufs[slot].nsamples   = frames;
        g_audioBufs[slot].looping    = false;
        ndspChnWaveBufAdd(0, &g_audioBufs[slot]);
        return slot;
    }

    if (g_audioBackend == 2 && g_csndRingL && g_csndRingR) {
        uint64_t play = csnd_playhead_frame();
        if (g_csndWriteFrame < play + 192 || g_csndWriteFrame > play + (CSND_RING_FRAMES - 768)) {
            g_csndWriteFrame = play + 768;
        }
        for (uint32_t i = 0; i < frames; ++i) {
            uint32_t idx = (uint32_t)((g_csndWriteFrame + i) & CSND_RING_MASK);
            g_csndRingL[idx] = stereo_pcm[i * 2 + 0];
            g_csndRingR[idx] = stereo_pcm[i * 2 + 1];
        }
        /* Zero a short guard tail ahead of the write cursor so pauses/silence never buzz */
        for (uint32_t i = 0; i < 384; ++i) {
            uint32_t idx = (uint32_t)((g_csndWriteFrame + frames + i) & CSND_RING_MASK);
            g_csndRingL[idx] = 0;
            g_csndRingR[idx] = 0;
        }
        uint32_t ring_bytes = CSND_RING_FRAMES * sizeof(int16_t);
        GSPGPU_FlushDataCache(g_csndRingL, ring_bytes);
        GSPGPU_FlushDataCache(g_csndRingR, ring_bytes);

        g_csndWriteFrame += frames;
        int slot = g_csndNextSlot;
        g_csndNextSlot = (g_csndNextSlot + 1) % AUDIO_SLOTS;
        g_csndSlotEnd[slot] = g_csndWriteFrame;
        return slot;
    }

    return -1;
}

int bw3ds_audio_slot_done(int slot) {
    if (!g_audioInited || slot < 0 || slot >= AUDIO_SLOTS) return 1;
    if (g_audioBackend == 1) {
        u8 st = g_audioBufs[slot].status;
        return (st == NDSP_WBUF_DONE || st == NDSP_WBUF_FREE) ? 1 : 0;
    }
    if (g_audioBackend == 2) {
        return (csnd_playhead_frame() >= g_csndSlotEnd[slot]) ? 1 : 0;
    }
    return 1;
}

/* Provide POSIX getrandom() for Rust std HashMap/random seeding on Nintendo 3DS */
ssize_t getrandom(void* buf, size_t buflen, unsigned int flags) {
    (void)flags;
    if (!buf || buflen == 0) return 0;
    uint8_t* out = (uint8_t*)buf;
    uint64_t state = svcGetSystemTick() ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < buflen; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out[i] = (uint8_t)(state & 0xFFu);
    }
    return (ssize_t)buflen;
}
