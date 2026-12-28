#include "ax_model_runner_axcl.hpp"
#include <string.h>
#include <fstream>
#include <memory>
#include <fcntl.h>
#include <algorithm>
#include "memory_utils.hpp"
#include "sample_log.h"
#include "axcl_manager.h"

#define AX_CMM_ALIGN_SIZE 128

static const char *AX_CMM_SESSION_NAME = "npu";

static void print_io_info(std::vector<ax_runner_tensor_t> &input, std::vector<ax_runner_tensor_t> &output)
{
    printf("\ninput size: %ld\n", input.size());
    for (uint32_t i = 0; i < input.size(); ++i)
    {
        // print shape info,like [batchsize x channel x height x width]
        auto &info = input[i];
        printf("    name: \e[1;32m%8s", info.sName.c_str());

        std::string dt = "unknown";

        printf(" \e[1;31m[%s] ", dt.c_str());

        std::string ct = "unknown";

        printf("\e[1;31m[%s]", ct.c_str());

        printf(" \n        \e[1;31m");

        for (int s = 0; s < info.vShape.size(); s++)
        {
            printf("%d", info.vShape[s]);
            if (s != info.vShape.size() - 1)
            {
                printf(" x ");
            }
        }
        printf("\e[0m\n\n");
    }

    printf("\noutput size: %ld\n", output.size());
    for (uint32_t i = 0; i < output.size(); ++i)
    {
        // print shape info,like [batchsize x channel x height x width]
        auto &info = output[i];
        printf("    name: \e[1;32m%8s \e[0m\n        \e[1;31m", info.sName.c_str());
        for (int s = 0; s < info.vShape.size(); s++)
        {
            printf("%d", info.vShape[s]);
            if (s != info.vShape.size() - 1)
            {
                printf(" x ");
            }
        }
        printf("\e[0m\n\n");
    }
}

static int prepare_io_struct_only(int grpid, axclrtEngineIOInfo io_info, axclrtEngineIO io, std::vector<ax_runner_tensor_t> &input, std::vector<ax_runner_tensor_t> &output, int _devid)
{
    auto inputNum = axcl_EngineGetNumInputs(io_info, _devid);
    auto outputNum = axcl_EngineGetNumOutputs(io_info, _devid);
    input.resize(inputNum);
    output.resize(outputNum);

    for (int32_t i = 0; i < inputNum; i++)
    {
        axclrtEngineIODims dims = {0};
        int ret = axcl_EngineGetInputDims(io_info, grpid, i, &dims, _devid);
        if (ret != 0)
        {
            printf("axcl_EngineGetInputDims failed, ret: %d\n", ret);
            return ret;
        }
        input[i].sName = axcl_EngineGetInputNameByIndex(io_info, i, _devid);
        input[i].vShape.resize(dims.dimCount);
        for (int32_t j = 0; j < dims.dimCount; j++)
        {
            input[i].vShape[j] = dims.dims[j];
        }
        input[i].nIdx = i;
        input[i].nSize = axcl_EngineGetInputSizeByIndex(io_info, grpid, i, _devid);

        input[i].phyAddr = 0;
        input[i].pVirAddr = 0;
    }

    for (int32_t i = 0; i < outputNum; i++)
    {
        axclrtEngineIODims dims = {0};
        int ret = axcl_EngineGetOutputDims(io_info, grpid, i, &dims, _devid);
        if (ret != 0)
        {
            printf("axcl_EngineGetOutputDims failed, ret: %d\n", ret);
            return ret;
        }
        output[i].sName = axcl_EngineGetOutputNameByIndex(io_info, i, _devid);
        output[i].vShape.resize(dims.dimCount);
        for (int32_t j = 0; j < dims.dimCount; j++)
        {
            output[i].vShape[j] = dims.dims[j];
        }
        output[i].nIdx = i;
        output[i].nSize = axcl_EngineGetOutputSizeByIndex(io_info, grpid, i, _devid);
        output[i].phyAddr = 0;
        output[i].pVirAddr = 0;
    }
    return 0;
}

static int prepare_io_with_alloc(int grpid, axclrtEngineIOInfo io_info, axclrtEngineIO io,
                                 std::vector<ax_runner_tensor_t> &input, std::vector<ax_runner_tensor_t> &output,
                                 int _devid, std::vector<std::string> skip_alloc_input_names = {}, std::vector<std::string> skip_alloc_output_names = {})
{
    int ret = prepare_io_struct_only(grpid, io_info, io, input, output, _devid);
    if (ret != 0)
    {
        printf("prepare_io_struct_only failed, ret: %d\n", ret);
        return ret;
    }

    for (int32_t i = 0; i < input.size(); i++)
    {
        if (std::find(skip_alloc_input_names.begin(), skip_alloc_input_names.end(), input[i].sName) != skip_alloc_input_names.end())
        {
            continue;
        }
        void *devPtr = nullptr;
        ret = axcl_Malloc(&devPtr, input[i].nSize, axclrtMemMallocPolicy::AXCL_MEM_MALLOC_HUGE_FIRST, _devid);
        if (ret != 0)
        {
            printf("axcl_Malloc failed, ret: %d\n", ret);
            return ret;
        }
        input[i].phyAddr = (unsigned long long)devPtr;
        input[i].pVirAddr = malloc(input[i].nSize);
        if (input[i].pVirAddr == nullptr)
        {
            printf("malloc failed, ret: %d\n", ret);
            return ret;
        }
        memset(input[i].pVirAddr, 0, input[i].nSize);
        axcl_Memset(devPtr, 0, input[i].nSize, _devid);
    }

    for (int32_t i = 0; i < output.size(); i++)
    {
        if (std::find(skip_alloc_output_names.begin(), skip_alloc_output_names.end(), output[i].sName) != skip_alloc_output_names.end())
        {
            continue;
        }
        void *devPtr = nullptr;
        ret = axcl_Malloc(&devPtr, output[i].nSize, axclrtMemMallocPolicy::AXCL_MEM_MALLOC_HUGE_FIRST, _devid);
        if (ret != 0)
        {
            printf("axcl_Malloc failed, ret: %d\n", ret);
            return ret;
        }
        output[i].phyAddr = (unsigned long long)devPtr;
        output[i].pVirAddr = malloc(output[i].nSize);
        if (output[i].pVirAddr == nullptr)
        {
            printf("malloc failed, ret: %d\n", ret);
            return ret;
        }
        memset(output[i].pVirAddr, 0, output[i].nSize);
        axcl_Memset(devPtr, 0, output[i].nSize, _devid);
    }
    return 0;
}

struct ax_joint_runner_ax650_handle_t
{
    uint64_t handle = 0;
    uint64_t context = 0;
    axclrtEngineIOInfo io_info = 0;
    std::vector<axclrtEngineIO> ios;
};

int ax_runner_axcl::sub_init()
{
    // 4. create context
    int ret = axcl_EngineCreateContext(m_handle->handle, &m_handle->context, dev_id);
    if (0 != ret)
    {
        ALOGE("AX_ENGINE_CreateContext");
        return ret;
    }
    // fprintf(stdout, "Engine creating context is done.\n");

    // 5. set io
    ret = axcl_EngineGetIOInfo(m_handle->handle, &m_handle->io_info, dev_id);
    if (0 != ret)
    {
        ALOGE("AX_ENGINE_GetIOInfo");
        return ret;
    }
    // fprintf(stdout, "Engine get io info is done. \n");

    ret = axcl_EngineGetShapeGroupsCount(m_handle->io_info, &group_count, dev_id);
    if (ret != 0)
    {
        axcl_EngineUnload(m_handle->handle, dev_id);
        return ret;
    }

    // 4. create io

    // fprintf(stdout, "Engine creating io is done. \n");

    // 6. alloc io

    m_handle->ios.resize(group_count);
    // m_handle->io_datas.resize(group_count);
    mgroup_input_tensors.resize(group_count);
    mgroup_output_tensors.resize(group_count);

    // memset(&m_handle->io_datas[0], 0, sizeof(AXCL_IO_DATA_T) * group_count);

    std::vector<std::string> skip_alloc_input_names;
    // 1. 分配 IO 资源
    for (size_t grpid = 0; grpid < group_count; grpid++)
    {
        ret = axcl_EngineCreateIO(m_handle->io_info, &m_handle->ios[grpid], dev_id);

        // 原有逻辑保持不变：Group 0 和 Last Group 分配物理内存，中间 Group 不分配
        if (grpid == 0)
        {
            ret = prepare_io_with_alloc(grpid, m_handle->io_info, m_handle->ios[grpid], mgroup_input_tensors[grpid], mgroup_output_tensors[grpid], dev_id);
            if (ret == 0)
            {
                for (const auto &t : mgroup_input_tensors[0])
                {
                    if (is_kv_cache_tensor_name(t.sName))
                        skip_alloc_input_names.push_back(t.sName);
                }
            }
        }
        else if (grpid == group_count - 1)
        {
            ret = prepare_io_with_alloc(grpid, m_handle->io_info, m_handle->ios[grpid], mgroup_input_tensors[grpid], mgroup_output_tensors[grpid], dev_id, skip_alloc_input_names);
        }
        else
        {
            ret = prepare_io_struct_only(grpid, m_handle->io_info, m_handle->ios[grpid], mgroup_input_tensors[grpid], mgroup_output_tensors[grpid], dev_id);
        }
        if (ret != 0)
            return ret;
    }

    // Ensure every K_cache[_j]/V_cache[_j] buffer is allocated independently and
    // sized for the maximum shape group, without aliasing distinct sub-layers.
    {
        std::map<std::string, size_t> max_kv_bytes;
        for (size_t grpid = 0; grpid < mgroup_input_tensors.size(); ++grpid)
        {
            for (const auto &t : mgroup_input_tensors[grpid])
            {
                if (is_kv_cache_tensor_name(t.sName))
                {
                    auto &cur = max_kv_bytes[t.sName];
                    cur = std::max(cur, (size_t)t.nSize);
                }
            }
        }

        auto realloc_kv_if_needed = [&](const char *name, size_t want_bytes) -> int {
            if (want_bytes == 0) return 0;
            auto &first_input = mgroup_input_tensors[0];
            for (auto &t : first_input)
            {
                if (t.sName != name) continue;
                if ((size_t)t.nSize >= want_bytes) return 0;

                // Free the original (smaller) buffers from group 0.
                if (t.phyAddr) axcl_Free((void *)t.phyAddr, dev_id);
                if (t.pVirAddr) free(t.pVirAddr);

                void *devPtr = nullptr;
                int ret = axcl_Malloc(&devPtr, want_bytes, axclrtMemMallocPolicy::AXCL_MEM_MALLOC_HUGE_FIRST, dev_id);
                if (ret != 0)
                {
                    ALOGE("axcl_Malloc(%s, %zu) failed, ret=%d", name, want_bytes, ret);
                    t.phyAddr = 0;
                    t.pVirAddr = nullptr;
                    return ret;
                }
                t.phyAddr = (unsigned long long)devPtr;
                t.pVirAddr = malloc(want_bytes);
                if (t.pVirAddr == nullptr)
                {
                    ALOGE("malloc(%s, %zu) failed", name, want_bytes);
                    axcl_Free(devPtr, dev_id);
                    t.phyAddr = 0;
                    return -1;
                }
                memset(t.pVirAddr, 0, want_bytes);
                axcl_Memset(devPtr, 0, want_bytes, dev_id);
                ALOGD("realloc %s buffer: group0_size=%d -> max_group_size=%zu", name, t.nSize, want_bytes);
                return 0;
            }
            // No KV tensor in group 0 (should not happen).
            ALOGW("KV tensor %s not found in group 0", name);
            return 0;
        };

        // Realloc each K_cache[_j]/V_cache[_j] independently in group 0; other
        // groups alias by exact tensor name below.
        for (const auto &kv : max_kv_bytes)
        {
            int ret = realloc_kv_if_needed(kv.first.c_str(), kv.second);
            if (ret != 0) return ret;
        }
    }

    if (group_count > 1)
    {
        auto &first_input = mgroup_input_tensors[0];
        auto &last_input = mgroup_input_tensors[group_count - 1];
        auto &last_output = mgroup_output_tensors[group_count - 1];
        for (size_t i = 0; i < last_input.size(); ++i)
        {
            if (std::find(skip_alloc_input_names.begin(), skip_alloc_input_names.end(), last_input[i].sName) != skip_alloc_input_names.end())
            {
                for (size_t j = 0; j < first_input.size(); ++j)
                {
                    if (first_input[j].sName == last_input[i].sName)
                    {
                        last_input[i].phyAddr = first_input[j].phyAddr;
                        last_input[i].pVirAddr = first_input[j].pVirAddr;
                        break;
                    }
                }
            }
        }

        for (size_t grpid = 1; grpid < group_count - 1; grpid++)
        {
            auto &input = mgroup_input_tensors[grpid];
            for (size_t i = 0; i < input.size(); i++)
            {
                if (i < last_input.size() && input[i].sName == last_input[i].sName)
                {
                    input[i].phyAddr = last_input[i].phyAddr;
                    input[i].pVirAddr = last_input[i].pVirAddr;
                }
                else
                {
                    for (size_t j = 0; j < last_input.size(); ++j)
                    {
                        if (last_input[j].sName == input[i].sName)
                        {
                            input[i].phyAddr = last_input[j].phyAddr;
                            input[i].pVirAddr = last_input[j].pVirAddr;
                            break;
                        }
                    }
                }
            }

            auto &output = mgroup_output_tensors[grpid];
            for (size_t i = 0; i < output.size(); i++)
            {
                if (i < last_output.size() && output[i].sName == last_output[i].sName)
                {
                    output[i].phyAddr = last_output[i].phyAddr;
                    output[i].pVirAddr = last_output[i].pVirAddr;
                }
                else
                {
                    for (size_t j = 0; j < last_output.size(); ++j)
                    {
                        if (last_output[j].sName == output[i].sName)
                        {
                            output[i].phyAddr = last_output[j].phyAddr;
                            output[i].pVirAddr = last_output[j].pVirAddr;
                            break;
                        }
                    }
                }
            }
        }
    }

    for (size_t grpid = 0; grpid < mgroup_input_tensors.size(); grpid++)
    {
        for (size_t i = 0; i < mgroup_input_tensors[grpid].size(); i++)
        {
            axcl_EngineSetInputBufferByIndex(m_handle->ios[grpid], i, (void *)mgroup_input_tensors[grpid][i].phyAddr, mgroup_input_tensors[grpid][i].nSize, dev_id);
        }
    }

    for (size_t grpid = 0; grpid < mgroup_output_tensors.size(); grpid++)
    {
        for (size_t i = 0; i < mgroup_output_tensors[grpid].size(); i++)
        {
            axcl_EngineSetOutputBufferByIndex(m_handle->ios[grpid], i, (void *)mgroup_output_tensors[grpid][i].phyAddr, mgroup_output_tensors[grpid][i].nSize, dev_id);
        }
    }

    if (!mgroup_output_tensors.empty())
        moutput_tensors = mgroup_output_tensors[0];
    if (!mgroup_input_tensors.empty())
        minput_tensors = mgroup_input_tensors[0];

    // print_io_info(minput_tensors, mtensors);

    build_tensor_maps();

    return ret;
}

int ax_runner_axcl::sub_init_reuse_io()
{
    int created_ios = 0;
    // create context
    int ret = axcl_EngineCreateContext(m_handle->handle, &m_handle->context, dev_id);
    if (ret != 0)
    {
        ALOGE("AX_ENGINE_CreateContext");
        return ret;
    }

    // get io info
    ret = axcl_EngineGetIOInfo(m_handle->handle, &m_handle->io_info, dev_id);
    if (ret != 0)
    {
        ALOGE("AX_ENGINE_GetIOInfo");
        return ret;
    }

    ret = axcl_EngineGetShapeGroupsCount(m_handle->io_info, &group_count, dev_id);
    if (ret != 0)
    {
        ALOGE("axcl_EngineGetShapeGroupsCount failed, ret=%d", ret);
        goto fail;
    }

    if ((int)mgroup_input_tensors.size() != group_count || (int)mgroup_output_tensors.size() != group_count)
    {
        ALOGE("reuse_io group_count mismatch: want=%d have_in=%zu have_out=%zu",
              group_count, mgroup_input_tensors.size(), mgroup_output_tensors.size());
        ret = -1;
        goto fail;
    }

    m_handle->ios.resize(group_count);
    for (int grpid = 0; grpid < group_count; ++grpid)
    {
        ret = axcl_EngineCreateIO(m_handle->io_info, &m_handle->ios[(size_t)grpid], dev_id);
        if (ret != 0)
        {
            ALOGE("axcl_EngineCreateIO(group=%d) failed, ret=%d", grpid, ret);
            goto fail;
        }
        created_ios = grpid + 1;

        for (const auto &tensor : mgroup_input_tensors[(size_t)grpid])
        {
            ret = axcl_EngineSetInputBufferByIndex(m_handle->ios[(size_t)grpid],
                                                  tensor.nIdx,
                                                  (void *)tensor.phyAddr,
                                                  tensor.nSize,
                                                  dev_id);
            if (ret != 0)
            {
                ALOGE("axcl_EngineSetInputBufferByIndex(group=%d idx=%u name=%s) failed, ret=%d",
                      grpid, tensor.nIdx, tensor.sName.c_str(), ret);
                goto fail;
            }
        }

        for (const auto &tensor : mgroup_output_tensors[(size_t)grpid])
        {
            ret = axcl_EngineSetOutputBufferByIndex(m_handle->ios[(size_t)grpid],
                                                   tensor.nIdx,
                                                   (void *)tensor.phyAddr,
                                                   tensor.nSize,
                                                   dev_id);
            if (ret != 0)
            {
                ALOGE("axcl_EngineSetOutputBufferByIndex(group=%d idx=%u name=%s) failed, ret=%d",
                      grpid, tensor.nIdx, tensor.sName.c_str(), ret);
                goto fail;
            }
        }
    }

    if (!mgroup_output_tensors.empty())
        moutput_tensors = mgroup_output_tensors[0];
    if (!mgroup_input_tensors.empty())
        minput_tensors = mgroup_input_tensors[0];

    build_tensor_maps();
    return 0;

fail:
    for (int i = 0; i < (int)m_handle->ios.size(); ++i)
    {
        // Destroy what we created so far (EngineDestroyIO is safe for valid handles only).
        if (i < created_ios)
            axcl_EngineDestroyIO(m_handle->ios[(size_t)i], dev_id);
    }
    m_handle->ios.clear();
    if (m_handle->io_info)
    {
        axcl_EngineDestroyIOInfo(m_handle->io_info, dev_id);
        m_handle->io_info = 0;
    }
    m_handle->context = 0;
    return ret;
}

int ax_runner_axcl::init(const char *model_file, int devid)
{
    if (!m_handle)
    {
        m_handle = new ax_joint_runner_ax650_handle_t;
    }
    memset(m_handle, 0, sizeof(ax_joint_runner_ax650_handle_t));
    this->dev_id = devid;

    int ret = axcl_EngineLoadFromFile(model_file, &m_handle->handle, dev_id);
    if (0 != ret)
    {
        ALOGE("AX_ENGINE_CreateHandle");
        return ret;
    }
    return sub_init();
}

bool ax_runner_axcl::has_handle_loaded() const
{
    return m_handle && m_handle->handle != 0;
}

int ax_runner_axcl::load_handle_reuse_io(const char *model_file, int devid)
{
    if (has_handle_loaded())
        return 0;

    // No prepared IO buffers yet → fall back to full init.
    if (mgroup_input_tensors.empty() || mgroup_output_tensors.empty() || group_count <= 0)
    {
        return init(model_file, devid);
    }

    if (!m_handle)
    {
        m_handle = new ax_joint_runner_ax650_handle_t;
    }
    // Only reset handle fields; keep IO buffers in mgroup_* vectors.
    m_handle->handle = 0;
    m_handle->context = 0;
    m_handle->io_info = 0;
    m_handle->ios.clear();

    this->dev_id = devid;

    int ret = axcl_EngineLoadFromFile(model_file, &m_handle->handle, dev_id);
    if (ret != 0)
    {
        ALOGE("AX_ENGINE_CreateHandle");
        return ret;
    }

    ret = sub_init_reuse_io();
    if (ret != 0)
    {
        axcl_EngineUnload(m_handle->handle, dev_id);
        m_handle->handle = 0;
        return ret;
    }
    return 0;
}

void ax_runner_axcl::unload_handle_keep_io()
{
    if (!has_handle_loaded())
        return;

    for (size_t grpid = 0; grpid < m_handle->ios.size(); ++grpid)
    {
        axcl_EngineDestroyIO(m_handle->ios[grpid], dev_id);
    }
    m_handle->ios.clear();

    if (m_handle->io_info)
    {
        axcl_EngineDestroyIOInfo(m_handle->io_info, dev_id);
        m_handle->io_info = 0;
    }

    axcl_EngineUnload(m_handle->handle, dev_id);
    m_handle->handle = 0;
    m_handle->context = 0;
}

int ax_runner_axcl::init(char *model_buffer, size_t model_size, int devid)
{
    if (!m_handle)
    {
        m_handle = new ax_joint_runner_ax650_handle_t;
    }
    memset(m_handle, 0, sizeof(ax_joint_runner_ax650_handle_t));
    this->dev_id = devid;

    void *devMem = nullptr;
    axcl_Malloc(&devMem, model_size, AXCL_MEM_MALLOC_NORMAL_ONLY, dev_id);

    axcl_Memcpy(devMem, model_buffer, model_size, AXCL_MEMCPY_HOST_TO_DEVICE, dev_id);

    int ret = axcl_EngineLoadFromMem(devMem, model_size, &m_handle->handle, dev_id);
    if (0 != ret)
    {
        ALOGE("AX_ENGINE_CreateHandle");
        return ret;
    }
    axcl_Free(devMem, dev_id);

    return sub_init();
}

void ax_runner_axcl::deinit()
{
    if (m_handle)
    {
        // Restore slot-0 binding and free extra slot buffers before the engine
        // buffers are freed, so the dedup-free loop sees the genuine engine K/V
        // device buffers (slot 0) rather than a leftover extra slot.
        kv_cache_slots_release();

        std::vector<unsigned long long> free_phy_addr;
        std::vector<void *> free_vir_addr;

        // Always free IO buffers if they were prepared, even when the model handle
        // has been dynamically unloaded (handle==0).
        const int grps = (group_count > 0) ? group_count : (int)mgroup_input_tensors.size();
        for (int grpid = 0; grpid < grps; grpid++)
        {
            if ((size_t)grpid < mgroup_output_tensors.size())
            {
                for (auto &tensor : mgroup_output_tensors[(size_t)grpid])
                {
                    if (tensor.phyAddr &&
                        free_phy_addr.end() == std::find(free_phy_addr.begin(), free_phy_addr.end(), tensor.phyAddr))
                    {
                        axcl_Free((void *)tensor.phyAddr, dev_id);
                        free_phy_addr.push_back(tensor.phyAddr);
                    }
                    if (tensor.pVirAddr &&
                        free_vir_addr.end() == std::find(free_vir_addr.begin(), free_vir_addr.end(), tensor.pVirAddr))
                    {
                        free(tensor.pVirAddr);
                        free_vir_addr.push_back(tensor.pVirAddr);
                    }
                }
            }

            if ((size_t)grpid < mgroup_input_tensors.size())
            {
                for (auto &tensor : mgroup_input_tensors[(size_t)grpid])
                {
                    if (tensor.phyAddr &&
                        free_phy_addr.end() == std::find(free_phy_addr.begin(), free_phy_addr.end(), tensor.phyAddr))
                    {
                        axcl_Free((void *)tensor.phyAddr, dev_id);
                        free_phy_addr.push_back(tensor.phyAddr);
                    }
                    if (tensor.pVirAddr &&
                        free_vir_addr.end() == std::find(free_vir_addr.begin(), free_vir_addr.end(), tensor.pVirAddr))
                    {
                        free(tensor.pVirAddr);
                        free_vir_addr.push_back(tensor.pVirAddr);
                    }
                }
            }
        }

        for (size_t grpid = 0; grpid < m_handle->ios.size(); ++grpid)
        {
            axcl_EngineDestroyIO(m_handle->ios[grpid], dev_id);
        }
        m_handle->ios.clear();

        if (m_handle->io_info)
        {
            axcl_EngineDestroyIOInfo(m_handle->io_info, dev_id);
            m_handle->io_info = 0;
        }

        if (m_handle->handle)
        {
            axcl_EngineUnload(m_handle->handle, dev_id);
            m_handle->handle = 0;
        }
        m_handle->context = 0;

        delete m_handle;
        m_handle = nullptr;
    }

    minput_tensors.clear();
    moutput_tensors.clear();

    map_input_tensors.clear();
    map_output_tensors.clear();

    mgroup_input_tensors.clear();
    mgroup_output_tensors.clear();

    map_group_input_tensors.clear();
    map_group_output_tensors.clear();
}

int ax_runner_axcl::get_algo_width() { return -1; }
int ax_runner_axcl::get_algo_height() { return -1; }

int ax_runner_axcl::set_input(int grpid, int idx, unsigned long long int phy_addr, unsigned long size, void * /*vir_addr*/)
{
    if (size < (unsigned long)get_input(grpid, idx).nSize)
    {
        ALOGE("set_input size %lu < %d", size, get_input(grpid, idx).nSize);
        return -1;
    }

    int ret = axcl_EngineSetInputBufferByIndex(m_handle->ios[grpid], idx, (void *)phy_addr, size, dev_id);
    if (0 != ret)
    {
        ALOGE("axcl_EngineSetInputBufferByIndex %d", ret);
        return ret;
    }
    auto &input = mgroup_input_tensors[grpid][idx];
    input.phyAddr = phy_addr;
    if (grpid == 0)
    {
        if ((size_t)idx < minput_tensors.size())
            minput_tensors[(size_t)idx].phyAddr = phy_addr;
        auto it = map_input_tensors.find(input.sName);
        if (it != map_input_tensors.end())
            it->second.phyAddr = phy_addr;
    }
    return ret;
}
int ax_runner_axcl::set_output(int grpid, int idx, unsigned long long int phy_addr, unsigned long size, void * /*vir_addr*/)
{
    if (size < get_output(grpid, idx).nSize)
    {
        ALOGE("set_output size %ld < %d", size, get_output(grpid, idx).nSize);
        return -1;
    }

    return axcl_EngineSetOutputBufferByIndex(m_handle->ios[grpid], idx, (void *)phy_addr, size, dev_id);
}

int ax_runner_axcl::set_input(int grpid, std::string name, unsigned long long int phy_addr, unsigned long size)
{
    if (size < get_input(grpid, name).nSize)
    {
        ALOGE("set_input size %ld < %d", size, mgroup_input_tensors[grpid][get_input(grpid, name).nIdx].nSize);
        return -1;
    }

    return axcl_EngineSetInputBufferByIndex(m_handle->ios[grpid], get_input(grpid, name).nIdx, (void *)phy_addr, size, dev_id);
}

int ax_runner_axcl::set_output(int grpid, std::string name, unsigned long long int phy_addr, unsigned long size)
{
    if (size < get_output(grpid, name).nSize)
    {
        ALOGE("set_output size %ld < %d", size, get_output(grpid, name).nSize);
        return -1;
    }

    return axcl_EngineSetOutputBufferByIndex(m_handle->ios[grpid], get_output(grpid, name).nIdx, (void *)phy_addr, size, dev_id);
}

ax_color_space_e ax_runner_axcl::get_color_space()
{
    return axdl_color_space_unknown;
}

int ax_runner_axcl::inference()
{
    return inference(0);
}

int ax_runner_axcl::inference(int grpid)
{
    if (!has_handle_loaded())
        return -1;

    if (_auto_sync_before_inference)
        for (size_t i = 0; i < mgroup_input_tensors[grpid].size(); i++)
            axcl_Memcpy((void *)mgroup_input_tensors[grpid][i].phyAddr, mgroup_input_tensors[grpid][i].pVirAddr, mgroup_input_tensors[grpid][i].nSize, AXCL_MEMCPY_HOST_TO_DEVICE, dev_id);

    auto ret = axcl_EngineExecute(m_handle->handle, m_handle->context, grpid, m_handle->ios[grpid], dev_id);
    if (ret != 0)
    {
        ALOGE("AX_ENGINE_Execute");
        return ret;
    }

    if (_auto_sync_after_inference)
        for (size_t i = 0; i < mgroup_output_tensors[grpid].size(); i++)
            axcl_Memcpy(mgroup_output_tensors[grpid][i].pVirAddr, (void *)mgroup_output_tensors[grpid][i].phyAddr, mgroup_output_tensors[grpid][i].nSize, AXCL_MEMCPY_DEVICE_TO_HOST, dev_id);

    return 0;
}

int ax_runner_axcl::inference_async(int grpid, void *stream)
{
    if (!has_handle_loaded())
        return -1;
    if (!stream)
        return inference(grpid);
    auto ret = axcl_EngineExecuteAsync(m_handle->handle, m_handle->context, grpid, m_handle->ios[grpid], (axclrtStream)stream, dev_id);
    if (ret != 0)
    {
        ALOGE("AX_ENGINE_ExecuteAsync ret=%d", ret);
        return ret;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Multi-slot KV cache (device-resident prefix cache)
// ---------------------------------------------------------------------------
size_t ax_runner_axcl::kv_cache_slots_prepare()
{
    kv_slot_tensors_.clear();
    kv_num_slots_ = 1;
    kv_active_slot_ = 0;
    if (!m_handle || mgroup_input_tensors.empty())
        return 0;

    const int ngrp = (int)mgroup_input_tensors.size();
    std::vector<std::string> kv_names;
    for (const auto &t : mgroup_input_tensors[0])
    {
        if (is_kv_cache_tensor_name(t.sName))
            kv_names.push_back(t.sName);
    }
    size_t per_slot_bytes = 0;
    for (const auto &name : kv_names)
    {
        KvSlotTensor st;
        st.name = name;
        st.idx_in_group.assign(ngrp, -1);
        unsigned long long slot0_phy = 0;
        size_t max_bytes = 0;
        for (int g = 0; g < ngrp; ++g)
        {
            for (size_t i = 0; i < mgroup_input_tensors[g].size(); ++i)
            {
                if (mgroup_input_tensors[g][i].sName != name) continue;
                st.idx_in_group[g] = (int)i;
                max_bytes = std::max(max_bytes, (size_t)mgroup_input_tensors[g][i].nSize);
                if (mgroup_input_tensors[g][i].phyAddr != 0 && slot0_phy == 0)
                    slot0_phy = mgroup_input_tensors[g][i].phyAddr;
                break;
            }
        }
        if (max_bytes == 0 || slot0_phy == 0)
        {
            ALOGW("kv slot: tensor %s not found / unallocated, skip", name.c_str());
            continue;
        }
        st.bytes = max_bytes;
        st.slot_phy.assign(1, slot0_phy); // slot 0 = borrowed engine device buffer
        st.slot_vir.assign(1, nullptr);
        per_slot_bytes += max_bytes;
        kv_slot_tensors_.push_back(std::move(st));
    }
    return kv_slot_tensors_.empty() ? 0 : per_slot_bytes;
}

int ax_runner_axcl::kv_cache_slots_alloc(int num_slots)
{
    if (num_slots <= 1 || kv_slot_tensors_.empty())
    {
        kv_num_slots_ = 1;
        return 1;
    }
    for (auto &st : kv_slot_tensors_) { st.slot_phy.resize(num_slots, 0); st.slot_vir.resize(num_slots, nullptr); }

    int achieved = 1;
    for (int s = 1; s < num_slots; ++s)
    {
        bool ok = true;
        for (auto &st : kv_slot_tensors_)
        {
            void *devPtr = nullptr;
            int ret = axcl_Malloc(&devPtr, st.bytes, axclrtMemMallocPolicy::AXCL_MEM_MALLOC_HUGE_FIRST, dev_id);
            if (ret != 0 || !devPtr)
            {
                ALOGW("kv slot: axcl_Malloc %s slot %d (%zu bytes) failed: %d", st.name.c_str(), s, st.bytes, ret);
                ok = false;
                break;
            }
            axcl_Memset(devPtr, 0, st.bytes, dev_id);
            st.slot_phy[s] = (unsigned long long)devPtr;
        }
        if (!ok)
        {
            for (auto &st : kv_slot_tensors_)
                if (st.slot_phy[s]) { axcl_Free((void *)st.slot_phy[s], dev_id); st.slot_phy[s] = 0; }
            break;
        }
        achieved = s + 1;
    }
    for (auto &st : kv_slot_tensors_) { st.slot_phy.resize(achieved); st.slot_vir.resize(achieved); }
    kv_num_slots_ = achieved;
    kv_active_slot_ = 0;
    return achieved;
}

int ax_runner_axcl::kv_cache_slots_set_count(int n)
{
    if (n < 1) n = 1;
    if (kv_slot_tensors_.empty()) { kv_num_slots_ = 1; return 1; }
    if (kv_active_slot_ >= n) kv_cache_slots_activate(0);
    for (auto &st : kv_slot_tensors_)
    {
        for (int s = n; s < (int)st.slot_phy.size(); ++s)
            if (st.slot_phy[s]) { axcl_Free((void *)st.slot_phy[s], dev_id); st.slot_phy[s] = 0; }
        if ((int)st.slot_phy.size() > n) { st.slot_phy.resize(n); st.slot_vir.resize(n); }
    }
    kv_num_slots_ = n;
    return n;
}

int ax_runner_axcl::kv_cache_slots_activate(int slot)
{
    if (kv_num_slots_ <= 1) return slot == 0 ? 0 : -1;
    if (slot < 0 || slot >= kv_num_slots_) return -1;
    if (slot == kv_active_slot_) return 0;

    const int ngrp = (int)mgroup_input_tensors.size();
    for (auto &st : kv_slot_tensors_)
    {
        const unsigned long long phy = st.slot_phy[slot];
        for (int g = 0; g < ngrp; ++g)
        {
            const int idx = st.idx_in_group[g];
            if (idx < 0) continue;
            int ret = set_input(g, idx, phy, st.bytes);
            if (ret != 0)
            {
                ALOGE("kv slot: set_input(grp=%d %s) slot %d failed: %d", g, st.name.c_str(), slot, ret);
                return ret;
            }
        }
    }
    if (!mgroup_input_tensors.empty())
        minput_tensors = mgroup_input_tensors[0];
    build_tensor_maps();
    kv_active_slot_ = slot;
    return 0;
}

void ax_runner_axcl::kv_cache_slots_release()
{
    if (kv_slot_tensors_.empty())
    {
        kv_num_slots_ = 1;
        kv_active_slot_ = 0;
        return;
    }
    if (kv_active_slot_ != 0)
        kv_cache_slots_activate(0);
    for (auto &st : kv_slot_tensors_)
    {
        for (int s = 1; s < (int)st.slot_phy.size(); ++s)
        {
            if (st.slot_phy[s])
                axcl_Free((void *)st.slot_phy[s], dev_id);
            st.slot_phy[s] = 0;
        }
    }
    kv_slot_tensors_.clear();
    kv_num_slots_ = 1;
    kv_active_slot_ = 0;
}
