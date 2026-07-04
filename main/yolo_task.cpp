/*
 * YOLO Object Detection Task — C++ implementation with extern "C" wrappers
 * for integration with camera and web server modules.
 *
 * Pipeline per inference cycle:
 *   1. yolo_task_post_frame() copies the 320×320 RGB888 frame (non-blocking).
 *   2. The YOLO task wakes up, runs the ESP-DL YOLO model.
 *   3. DFL decoding and Class-Specific NMS are performed on the output.
 *   4. Results are stored in a thread-safe global structure for consumption by HTTP/SSE.
 *
 * Task pinning:
 *   Core 0  – YOLO detection task (heavy inference)
 *   Core 1  – frame_processing_task (H.264 stream & PPA)
 */

#include "yolo_task.h"
#include "example_config.h"
#include "dl_model_base.hpp"
#include "dl_image_preprocessor.hpp"
#include "dl_math.hpp"

#include "esp_log.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

#include <atomic>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

static const char *TAG = "yolo_detect";

#define FACE_IMG_WIDTH  FINAL_WIDTH
#define FACE_IMG_HEIGHT FINAL_HEIGHT
#define FACE_IMG_BYTES  (FACE_IMG_WIDTH * FACE_IMG_HEIGHT * 3)

// ── Model Symbol ─────────────────────────────────────────────────────────────
extern const uint8_t yolo26_cards_final_espdl[] asm("_binary_yolo26_cards_final_espdl_start");

static dl::Model *g_yolo_model = nullptr;
static dl::image::ImagePreprocessor *g_image_preprocessor = nullptr;

// ── Frame ping-pong ──────────────────────────────────────────────────────────
static uint8_t          *g_frame_buf  = nullptr;
static SemaphoreHandle_t g_frame_sem  = nullptr;  // binary: signals new frame
static std::atomic<bool> g_frame_busy{false};     // true while task is busy

// ── Result storage ───────────────────────────────────────────────────────────
static SemaphoreHandle_t g_result_mutex = nullptr;

#define MAX_DETECTIONS 20
static struct {
    char name[32];
    float score;
    int x1, y1, x2, y2;
} g_detections[MAX_DETECTIONS];
static int g_num_detections = 0;

// ── 52 Playing Card Classes ──────────────────────────────────────────────────
const char* coco_classes[52] = {
    "10C", "10D", "10H", "10S", "2C", "2D", "2H", "2S", "3C", "3D", "3H", "3S", "4C", "4D", "4H", "4S",
    "5C", "5D", "5H", "5S", "6C", "6D", "6H", "6S", "7C", "7D", "7H", "7S", "8C", "8D", "8H", "8S",
    "9C", "9D", "9H", "9S", "AC", "AD", "AH", "AS", "JC", "JD", "JH", "JS", "KC", "KD", "KH", "KS",
    "QC", "QD", "QH", "QS"
};

// ── Anchor Grid Generation ───────────────────────────────────────────────────
struct AnchorInfo {
    float center_x;
    float center_y;
    float stride;
};
static AnchorInfo anchors[2100];
static bool anchors_initialized = false;

static void init_anchors() {
    if (anchors_initialized) return;
    int idx = 0;
    // Stage 0: 40x40 (stride 8, offset 4)
    for (int y = 0; y < 40; y++) {
        for (int x = 0; x < 40; x++) {
            anchors[idx++] = { (float)x * 8.f + 4.f, (float)y * 8.f + 4.f, 8.f };
        }
    }
    // Stage 1: 20x20 (stride 16, offset 8)
    for (int y = 0; y < 20; y++) {
        for (int x = 0; x < 20; x++) {
            anchors[idx++] = { (float)x * 16.f + 8.f, (float)y * 16.f + 8.f, 16.f };
        }
    }
    // Stage 2: 10x10 (stride 32, offset 16)
    for (int y = 0; y < 10; y++) {
        for (int x = 0; x < 10; x++) {
            anchors[idx++] = { (float)x * 32.f + 16.f, (float)y * 32.f + 16.f, 32.f };
        }
    }
    anchors_initialized = true;
    ESP_LOGI(TAG, "Initialized %d anchors for 320x320 YOLO model", idx);
}

// ── NMS and DFL Helpers ──────────────────────────────────────────────────────
struct Box {
    int class_idx;
    float score;
    float x1, y1, x2, y2;
};

static float ioU(const Box &a, const Box &b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    
    if (x1 >= x2 || y1 >= y2) return 0.0f;
    
    float intersection = (x2 - x1) * (y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    
    return intersection / (area_a + area_b - intersection);
}

static void apply_nms(std::vector<Box> &boxes, float iou_threshold) {
    std::sort(boxes.begin(), boxes.end(), [](const Box &a, const Box &b) {
        return a.score > b.score;
    });
    
    std::vector<bool> active(boxes.size(), true);
    for (size_t i = 0; i < boxes.size(); i++) {
        if (!active[i]) continue;
        for (size_t j = i + 1; j < boxes.size(); j++) {
            if (!active[j]) continue;
            if (boxes[i].class_idx == boxes[j].class_idx) { // class-specific NMS
                if (ioU(boxes[i], boxes[j]) > iou_threshold) {
                    active[j] = false;
                }
            }
        }
    }
    
    std::vector<Box> filtered;
    for (size_t i = 0; i < boxes.size(); i++) {
        if (active[i]) filtered.push_back(boxes[i]);
    }
    boxes = std::move(filtered);
}

static float boundary_dfl_int8(const int8_t *data, int anchor_idx, int start_ch, float scale, bool channel_last, int reg_max, int total_channels) {
    if (reg_max == 1) {
        int idx = channel_last ? (anchor_idx * total_channels + start_ch) : (start_ch * 2100 + anchor_idx);
        return (float)data[idx] * scale;
    }
    float x[16];
    float max_val = -1e9f;
    for (int i = 0; i < 16; i++) {
        int idx = channel_last ? (anchor_idx * total_channels + (start_ch + i)) : ((start_ch + i) * 2100 + anchor_idx);
        x[i] = (float)data[idx] * scale;
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < 16; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float val = 0.0f;
    for (int i = 0; i < 16; i++) {
        val += (x[i] / sum) * i;
    }
    return val;
}

static float boundary_dfl_int16(const int16_t *data, int anchor_idx, int start_ch, float scale, bool channel_last, int reg_max, int total_channels) {
    if (reg_max == 1) {
        int idx = channel_last ? (anchor_idx * total_channels + start_ch) : (start_ch * 2100 + anchor_idx);
        return (float)data[idx] * scale;
    }
    float x[16];
    float max_val = -1e9f;
    for (int i = 0; i < 16; i++) {
        int idx = channel_last ? (anchor_idx * total_channels + (start_ch + i)) : ((start_ch + i) * 2100 + anchor_idx);
        x[i] = (float)data[idx] * scale;
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < 16; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float val = 0.0f;
    for (int i = 0; i < 16; i++) {
        val += (x[i] / sum) * i;
    }
    return val;
}

static float boundary_dfl_float(const float *data, int anchor_idx, int start_ch, bool channel_last, int reg_max, int total_channels) {
    if (reg_max == 1) {
        int idx = channel_last ? (anchor_idx * total_channels + start_ch) : (start_ch * 2100 + anchor_idx);
        return data[idx];
    }
    float x[16];
    float max_val = -1e9f;
    for (int i = 0; i < 16; i++) {
        int idx = channel_last ? (anchor_idx * total_channels + (start_ch + i)) : ((start_ch + i) * 2100 + anchor_idx);
        x[i] = data[idx];
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < 16; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float val = 0.0f;
    for (int i = 0; i < 16; i++) {
        val += (x[i] / sum) * i;
    }
    return val;
}

// ── Task function ─────────────────────────────────────────────────────────────
static void yolo_task_fn(void * /*arg*/)
{
    ESP_LOGI(TAG, "YOLO Task started (free stack: %u)", uxTaskGetStackHighWaterMark(NULL));
    init_anchors();

    // Load models here (inside the task) so that the caller's init sequence
    // is not blocked by flash reads.
    ESP_LOGI(TAG, "Creating Model from flash address %p...", yolo26_cards_final_espdl);
    
    // Check header signature to provide friendly diagnostics if the user hasn't overwritten the placeholder
    if (strncmp((const char*)yolo26_cards_final_espdl, "DUMMY", 5) == 0) {
        ESP_LOGE(TAG, "CRITICAL ERROR: The embedded model is still the placeholder dummy!");
        ESP_LOGE(TAG, "Please overwrite main/yolo26_cards_final.espdl with the actual model file and rebuild.");
        while (true) {
            vTaskDelay(pdMS_TO_TICKS(1000));
        }
    }

    g_yolo_model = new dl::Model(
        (const char *)yolo26_cards_final_espdl,
        fbs::MODEL_LOCATION_IN_FLASH_RODATA
    );
    g_yolo_model->minimize();
    
    g_image_preprocessor = new dl::image::ImagePreprocessor(
        g_yolo_model, 
        {0.f, 0.f, 0.f},     // Mean
        {255.f, 255.f, 255.f} // Std (divides by 255.0 to map range [0, 255] to [0.0, 1.0])
    );
    ESP_LOGI(TAG, "YOLO model loaded successfully — ready");

    TickType_t last_log_tick = 0;
    while (true) {
        // Block until a new frame has been posted.
        xSemaphoreTake(g_frame_sem, portMAX_DELAY);

        // Build esp-dl image descriptor (points into our private buffer).
        dl::image::img_t img;
        img.data     = g_frame_buf;
        img.width    = FACE_IMG_WIDTH;
        img.height   = FACE_IMG_HEIGHT;
        img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;

        // Run Preprocessor
        g_image_preprocessor->preprocess(img);

        // Run inference
        g_yolo_model->run();

        // Get single concatenated output tensor of shape [1, 144, 2100]
        dl::TensorBase *output_tensor = g_yolo_model->get_output();
        if (!output_tensor) {
            ESP_LOGE(TAG, "Failed to get model output tensor!");
            g_frame_busy.store(false);
            continue;
        }

        // Auto-detect layout and channels based on output tensor shape
        bool channel_last = false;
        int total_channels = 144;
        if (output_tensor->shape.size() >= 3) {
            if (output_tensor->shape[1] == 2100) {
                channel_last = true;
                total_channels = output_tensor->shape[2];
            } else {
                channel_last = false;
                total_channels = output_tensor->shape[1];
            }
        }

        int reg_max = 16;
        int class_start_ch = 64;
        int class_end_ch = 144;
        
        bool boxes_first = true;
        if (total_channels == 84 || total_channels == 56) {
            reg_max = 1;
            int num_classes = total_channels - 4;
            
            // Auto-detect whether coordinates are first (0..3) or last (num_classes..num_classes+3)
            int64_t sum_first = 0;
            int64_t sum_last = 0;
            if (output_tensor->dtype == dl::DATA_TYPE_INT8) {
                const int8_t *data = (const int8_t *)output_tensor->data;
                for (int a = 0; a < 2100; a += 10) {
                    for (int c = 0; c < 4; c++) {
                        int idx_first = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                        int idx_last  = channel_last ? (a * total_channels + (num_classes + c)) : ((num_classes + c) * 2100 + a);
                        sum_first += data[idx_first];
                        sum_last  += data[idx_last];
                    }
                }
            } else if (output_tensor->dtype == dl::DATA_TYPE_INT16) {
                const int16_t *data = (const int16_t *)output_tensor->data;
                for (int a = 0; a < 2100; a += 10) {
                    for (int c = 0; c < 4; c++) {
                        int idx_first = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                        int idx_last  = channel_last ? (a * total_channels + (num_classes + c)) : ((num_classes + c) * 2100 + a);
                        sum_first += data[idx_first];
                        sum_last  += data[idx_last];
                    }
                }
            } else if (output_tensor->dtype == dl::DATA_TYPE_FLOAT) {
                const float *data = (const float *)output_tensor->data;
                for (int a = 0; a < 2100; a += 10) {
                    for (int c = 0; c < 4; c++) {
                        int idx_first = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                        int idx_last  = channel_last ? (a * total_channels + (num_classes + c)) : ((num_classes + c) * 2100 + a);
                        sum_first += (int64_t)data[idx_first];
                        sum_last  += (int64_t)data[idx_last];
                    }
                }
            }
            if (sum_last > sum_first) {
                boxes_first = false;
            }
        }

        int ch_left, ch_top, ch_right, ch_bottom;
        if (total_channels == 84 || total_channels == 56) {
            int num_classes = total_channels - 4;
            if (boxes_first) {
                class_start_ch = 4;
                class_end_ch = total_channels;
                ch_left   = 0;
                ch_top    = 1;
                ch_right  = 2;
                ch_bottom = 3;
            } else {
                class_start_ch = 0;
                class_end_ch = num_classes;
                ch_left   = num_classes;
                ch_top    = num_classes + 1;
                ch_right  = num_classes + 2;
                ch_bottom = num_classes + 3;
            }
        } else {
            ch_left   = 0;
            ch_top    = 16;
            ch_right  = 32;
            ch_bottom = 48;
        }

        static bool logged_shape = false;
        if (!logged_shape) {
            std::string shape_str = "[";
            for (int s : output_tensor->shape) {
                shape_str += std::to_string(s) + " ";
            }
            shape_str += "]";
            ESP_LOGI(TAG, "YOLO output shape: %s, dtype: %d, exponent: %d (Detected %s layout, %d channels, reg_max=%d, boxes_first=%s)", 
                     shape_str.c_str(), output_tensor->dtype, (int)output_tensor->exponent,
                     channel_last ? "Channel-Last" : "Channel-First",
                     total_channels, reg_max, boxes_first ? "yes" : "no");
            logged_shape = true;
        }

        std::vector<Box> candidate_boxes;
        float score_threshold = 0.25f;
        float iou_threshold   = 0.45f;
        float scale = powf(2.0f, output_tensor->exponent);
        float raw_thr = logf(score_threshold / (1.0f - score_threshold)); // Inverse sigmoid

        if (output_tensor->dtype == dl::DATA_TYPE_INT8) {
            const int8_t *data = (const int8_t *)output_tensor->data;
            int8_t quant_thr = (int8_t)(raw_thr / scale);
            
            for (int a = 0; a < 2100; a++) {
                int8_t max_class_val = -128;
                int max_class_idx = -1;
                // Scan classes dynamically based on detected configuration
                for (int c = class_start_ch; c < class_end_ch; c++) {
                    int idx = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                    int8_t val = data[idx];
                    if (val > max_class_val) {
                        max_class_val = val;
                        max_class_idx = c - class_start_ch;
                    }
                }
                if (max_class_val > quant_thr) {
                    float score = 1.0f / (1.0f + expf(-((float)max_class_val * scale)));
                    float center_x = anchors[a].center_x;
                    float center_y = anchors[a].center_y;
                    float stride   = anchors[a].stride;
                    
                    float dist_left   = boundary_dfl_int8(data, a, ch_left, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_top    = boundary_dfl_int8(data, a, ch_top, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_right  = boundary_dfl_int8(data, a, ch_right, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_bottom = boundary_dfl_int8(data, a, ch_bottom, scale, channel_last, reg_max, total_channels) * stride;
                    
                    Box box;
                    box.class_idx = max_class_idx;
                    box.score = score;
                    box.x1 = DL_CLIP(center_x - dist_left, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y1 = DL_CLIP(center_y - dist_top, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    box.x2 = DL_CLIP(center_x + dist_right, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y2 = DL_CLIP(center_y + dist_bottom, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    candidate_boxes.push_back(box);
                }
            }
        } else if (output_tensor->dtype == dl::DATA_TYPE_INT16) {
            const int16_t *data = (const int16_t *)output_tensor->data;
            int16_t quant_thr = (int16_t)(raw_thr / scale);
            
            for (int a = 0; a < 2100; a++) {
                int16_t max_class_val = -32768;
                int max_class_idx = -1;
                for (int c = class_start_ch; c < class_end_ch; c++) {
                    int idx = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                    int16_t val = data[idx];
                    if (val > max_class_val) {
                        max_class_val = val;
                        max_class_idx = c - class_start_ch;
                    }
                }
                if (max_class_val > quant_thr) {
                    float score = 1.0f / (1.0f + expf(-((float)max_class_val * scale)));
                    float center_x = anchors[a].center_x;
                    float center_y = anchors[a].center_y;
                    float stride   = anchors[a].stride;
                    
                    float dist_left   = boundary_dfl_int16(data, a, ch_left, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_top    = boundary_dfl_int16(data, a, ch_top, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_right  = boundary_dfl_int16(data, a, ch_right, scale, channel_last, reg_max, total_channels) * stride;
                    float dist_bottom = boundary_dfl_int16(data, a, ch_bottom, scale, channel_last, reg_max, total_channels) * stride;
                    
                    Box box;
                    box.class_idx = max_class_idx;
                    box.score = score;
                    box.x1 = DL_CLIP(center_x - dist_left, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y1 = DL_CLIP(center_y - dist_top, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    box.x2 = DL_CLIP(center_x + dist_right, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y2 = DL_CLIP(center_y + dist_bottom, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    candidate_boxes.push_back(box);
                }
            }
        } else if (output_tensor->dtype == dl::DATA_TYPE_FLOAT) {
            const float *data = (const float *)output_tensor->data;
            
            for (int a = 0; a < 2100; a++) {
                float max_class_val = -1e9f;
                int max_class_idx = -1;
                for (int c = class_start_ch; c < class_end_ch; c++) {
                    int idx = channel_last ? (a * total_channels + c) : (c * 2100 + a);
                    float val = data[idx];
                    if (val > max_class_val) {
                        max_class_val = val;
                        max_class_idx = c - class_start_ch;
                    }
                }
                if (max_class_val > raw_thr) {
                    float score = 1.0f / (1.0f + expf(-max_class_val));
                    float center_x = anchors[a].center_x;
                    float center_y = anchors[a].center_y;
                    float stride   = anchors[a].stride;
                    
                    float dist_left   = boundary_dfl_float(data, a, ch_left, channel_last, reg_max, total_channels) * stride;
                    float dist_top    = boundary_dfl_float(data, a, ch_top, channel_last, reg_max, total_channels) * stride;
                    float dist_right  = boundary_dfl_float(data, a, ch_right, channel_last, reg_max, total_channels) * stride;
                    float dist_bottom = boundary_dfl_float(data, a, ch_bottom, channel_last, reg_max, total_channels) * stride;
                    
                    Box box;
                    box.class_idx = max_class_idx;
                    box.score = score;
                    box.x1 = DL_CLIP(center_x - dist_left, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y1 = DL_CLIP(center_y - dist_top, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    box.x2 = DL_CLIP(center_x + dist_right, 0.0f, (float)FACE_IMG_WIDTH - 1);
                    box.y2 = DL_CLIP(center_y + dist_bottom, 0.0f, (float)FACE_IMG_HEIGHT - 1);
                    candidate_boxes.push_back(box);
                }
            }
        }

        // Apply Non-Maximum Suppression (NMS)
        apply_nms(candidate_boxes, iou_threshold);

        // Store result under mutex
        if (xSemaphoreTake(g_result_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            g_num_detections = std::min((int)candidate_boxes.size(), MAX_DETECTIONS);
            for (int i = 0; i < g_num_detections; i++) {
                strncpy(g_detections[i].name, coco_classes[candidate_boxes[i].class_idx], sizeof(g_detections[i].name) - 1);
                g_detections[i].name[sizeof(g_detections[i].name) - 1] = '\0';
                g_detections[i].score = candidate_boxes[i].score;
                g_detections[i].x1 = (int)candidate_boxes[i].x1;
                g_detections[i].y1 = (int)candidate_boxes[i].y1;
                g_detections[i].x2 = (int)candidate_boxes[i].x2;
                g_detections[i].y2 = (int)candidate_boxes[i].y2;
            }
            
            TickType_t now = xTaskGetTickCount();
            if ((now - last_log_tick) >= pdMS_TO_TICKS(1000)) {
                if (g_num_detections > 0) {
                    ESP_LOGI(TAG, "YOLO: detected %d objects (first: %s, %.1f%%)", 
                             g_num_detections, g_detections[0].name, g_detections[0].score * 100.f);
                } else {
                    ESP_LOGD(TAG, "YOLO: no detections");
                }
                last_log_tick = now;
            }
            xSemaphoreGive(g_result_mutex);
        }

        // Allow the next frame to be posted.
        g_frame_busy.store(false);
    }
}

// ── Public C-linkage API ──────────────────────────────────────────────────────
extern "C" {

void yolo_task_init(void)
{
    ESP_LOGI(TAG, "YOLO object detection task_init entered");

    g_frame_buf = static_cast<uint8_t *>(
        heap_caps_malloc(FACE_IMG_BYTES, MALLOC_CAP_SPIRAM));
    ESP_LOGI(TAG, "frame buf alloc: %p (need %d bytes)", g_frame_buf, FACE_IMG_BYTES);
    if (!g_frame_buf) {
        ESP_LOGE(TAG, "Failed to allocate frame buffer");
        return;
    }

    g_frame_sem    = xSemaphoreCreateBinary();
    g_result_mutex = xSemaphoreCreateMutex();
    if (!g_frame_sem || !g_result_mutex) {
        ESP_LOGE(TAG, "Failed to create synchronization primitives");
        return;
    }

    // Pin to Core 0; frame_processing_task runs on Core 1.
    // 64 KB stack: esp-dl C++ objects need generous stack space.
    BaseType_t rc = xTaskCreatePinnedToCore(
        yolo_task_fn, "yolo_detect", 65536, nullptr, 4, nullptr, 0);
    if (rc != pdPASS) {
        ESP_LOGE(TAG, "xTaskCreatePinnedToCore failed (%d)", rc);
        return;
    }
    ESP_LOGI(TAG, "YOLO detection task started on Core 0 (stack 64KB)");
}

void yolo_task_post_frame(const uint8_t *rgb888, int width, int height)
{
    if (!g_frame_buf || !g_frame_sem) {
        return;
    }
    // Non-blocking: drop frame if task is still processing the previous one.
    bool expected = false;
    if (!g_frame_busy.compare_exchange_strong(expected, true)) {
        return;
    }
    size_t copy_len = (size_t)(width * height * 3);
    if (copy_len > FACE_IMG_BYTES) {
        copy_len = FACE_IMG_BYTES;
    }
    memcpy(g_frame_buf, rgb888, copy_len);
    xSemaphoreGive(g_frame_sem);
}

// Backwards-compatible result interface (returns the first detection)
void yolo_task_get_result(char *buf, size_t buf_len, float *score, int *x1, int *y1, int *x2, int *y2)
{
    if (!buf || buf_len == 0) {
        return;
    }
    if (g_result_mutex &&
        xSemaphoreTake(g_result_mutex, pdMS_TO_TICKS(10)) == pdTRUE)
    {
        if (g_num_detections > 0) {
            strncpy(buf, g_detections[0].name, buf_len - 1);
            buf[buf_len - 1] = '\0';
            if (score) *score = g_detections[0].score;
            if (x1) *x1 = g_detections[0].x1;
            if (y1) *y1 = g_detections[0].y1;
            if (x2) *x2 = g_detections[0].x2;
            if (y2) *y2 = g_detections[0].y2;
        } else {
            strncpy(buf, "no_face", buf_len - 1);
            buf[buf_len - 1] = '\0';
            if (score) *score = 0.0f;
            if (x1) *x1 = 0;
            if (y1) *y1 = 0;
            if (x2) *x2 = 0;
            if (y2) *y2 = 0;
        }
        xSemaphoreGive(g_result_mutex);
    } else {
        strncpy(buf, "unknown", buf_len - 1);
        buf[buf_len - 1] = '\0';
        if (score) *score = 0.0f;
        if (x1) *x1 = 0;
        if (y1) *y1 = 0;
        if (x2) *x2 = 0;
        if (y2) *y2 = 0;
    }
}

// Multi-detection JSON result interface
void yolo_task_get_json(char *buf, size_t buf_len)
{
    if (!buf || buf_len == 0) return;
    
    if (g_result_mutex && xSemaphoreTake(g_result_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
        int offset = snprintf(buf, buf_len, "{\"boxes\":[");
        for (int i = 0; i < g_num_detections; i++) {
            int written = snprintf(buf + offset, buf_len - offset,
                "{\"class\":\"%s\",\"score\":%.4f,\"x1\":%d,\"y1\":%d,\"x2\":%d,\"y2\":%d}%s",
                g_detections[i].name,
                g_detections[i].score,
                g_detections[i].x1,
                g_detections[i].y1,
                g_detections[i].x2,
                g_detections[i].y2,
                (i == g_num_detections - 1) ? "" : ","
            );
            if (written > 0) {
                offset += written;
            }
            if (offset >= (int)buf_len) break;
        }
        snprintf(buf + offset, buf_len - offset, "]}");
        xSemaphoreGive(g_result_mutex);
    } else {
        snprintf(buf, buf_len, "{\"boxes\":[]}");
    }
}

} // extern "C"
