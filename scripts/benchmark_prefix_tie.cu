#include "ordered_sum_controls.cuh"
#include "ordered_sum_transpose.cuh"
#include "prefix_tie_mask.cuh"

void launch_prefix_benchmark(unsigned method, const float* row, float* column, float* output,
    unsigned count, cudaStream_t stream)
{
    unsigned blocks = (count * 32 + 127) / 128;
    switch (method) {
    case 0:
        direct<false><<<(count + 127) / 128, 128, 0, stream>>>(row, output, count);
        break;
    case 1:
        direct<true><<<(count + 127) / 128, 128, 0, stream>>>(column, output, count);
        break;
    case 2:
        grouped<32, Packed, false><<<blocks, 128, 0, stream>>>(row, output, count);
        break;
    case 3:
        grouped<32, Packed, true><<<blocks, 128, 0, stream>>>(row, output, count);
        break;
    case 4:
        prefix_tie_mask<<<blocks, 128, 0, stream>>>(row, output, count, nullptr);
        break;
    case 5:
        transpose_ordered_input<<<dim3(8, (count + 31) / 32), dim3(32, 8), 0, stream>>>(row, column,
            count);
        direct<true><<<(count + 127) / 128, 128, 0, stream>>>(column, output, count);
        break;
    default:
        throw std::runtime_error("invalid benchmark method");
    }
    checked(cudaGetLastError());
}

int main(int argc, char** argv)
{
    unsigned original, k;
    if (argc != 2 || !(std::cin >> original >> k) || original != 144 || k != 256) {
        return 2;
    }
    std::vector<unsigned> original_words(original * k);
    for (auto& word : original_words) {
        if (!(std::cin >> word)) {
            return 3;
        }
    }
    std::ofstream saved(argv[1], std::ios::binary);
    if (!saved) {
        throw std::runtime_error("cannot create output evidence");
    }
    cudaDeviceProp property;
    checked(cudaGetDeviceProperties(&property, 0));
    std::cout << "device " << property.name << '\n';
    std::size_t free, total;
    checked(cudaMemGetInfo(&free, &total));
    if (free < 512 * 1024 * 1024ULL) {
        return 4;
    }
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (unsigned count : {144U, 1152U, 9216U}) {
        std::vector<unsigned> row(count * k), column(row.size());
        std::vector<unsigned> expected(count), actual(count), admissions(count);
        for (unsigned index = 0; index < count; ++index) {
            float state = 0;
            for (unsigned j = 0; j < k; ++j) {
                unsigned word = original_words[(index % original) * k + j];
                row[index * k + j] = column[j * count + index] = word;
                float value;
                std::memcpy(&value, &word, sizeof(value));
                state = state + value;
            }
            std::memcpy(&expected[index], &state, sizeof(state));
        }
        float *a, *b, *output;
        unsigned* device_admissions;
        checked(cudaMalloc(&a, row.size() * sizeof(unsigned)));
        checked(cudaMalloc(&b, column.size() * sizeof(unsigned)));
        checked(cudaMalloc(&output, count * sizeof(unsigned)));
        checked(cudaMalloc(&device_admissions, count * sizeof(unsigned)));
        checked(cudaMemcpy(a, row.data(), row.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
        checked(cudaMemcpy(b, column.data(), column.size() * sizeof(unsigned),
            cudaMemcpyHostToDevice));
        std::array<cudaGraph_t, 6> graphs;
        std::array<cudaGraphExec_t, 6> executables;
        auto verify = [&]() {
            checked(cudaStreamSynchronize(stream));
            checked(cudaMemcpy(actual.data(), output, count * sizeof(unsigned),
                cudaMemcpyDeviceToHost));
            if (actual != expected) {
                throw std::runtime_error("ordered output mismatch");
            }
        };
        for (unsigned method = 0; method < 6; ++method) {
            launch_prefix_benchmark(method, a, b, output, count, stream);
            verify();
            saved.write(reinterpret_cast<const char*>(actual.data()),
                actual.size() * sizeof(unsigned));
            checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (unsigned repeat = 0; repeat < 32; ++repeat) {
                launch_prefix_benchmark(method, a, b, output, count, stream);
            }
            checked(cudaStreamEndCapture(stream, &graphs[method]));
            checked(cudaGraphInstantiate(&executables[method], graphs[method], nullptr, nullptr,
                0));
            checked(cudaGraphLaunch(executables[method], stream));
            verify();
        }
        for (unsigned round = 0; round < 7; ++round) {
            for (unsigned position = 0; position < 6; ++position) {
                unsigned method = (round + position) % 6;
                cudaEvent_t begin, end;
                checked(cudaEventCreate(&begin));
                checked(cudaEventCreate(&end));
                checked(cudaEventRecord(begin, stream));
                for (unsigned repeat = 0; repeat < 10; ++repeat) {
                    checked(cudaGraphLaunch(executables[method], stream));
                }
                checked(cudaEventRecord(end, stream));
                checked(cudaEventSynchronize(end));
                float milliseconds;
                checked(cudaEventElapsedTime(&milliseconds, begin, end));
                std::cout << "sample " << count << ' ' << method << ' ' << round << ' '
                          << milliseconds / 320 << '\n';
                checked(cudaEventDestroy(begin));
                checked(cudaEventDestroy(end));
                verify();
            }
        }
        prefix_tie_mask<<<(count * 32 + 127) / 128, 128, 0, stream>>>(a, output, count,
            device_admissions);
        checked(cudaGetLastError());
        verify();
        checked(cudaMemcpy(admissions.data(), device_admissions, count * sizeof(unsigned),
            cudaMemcpyDeviceToHost));
        saved.write(reinterpret_cast<const char*>(admissions.data()),
            admissions.size() * sizeof(unsigned));
        for (unsigned method = 0; method < 6; ++method) {
            checked(cudaGraphExecDestroy(executables[method]));
            checked(cudaGraphDestroy(graphs[method]));
        }
        checked(cudaFree(a));
        checked(cudaFree(b));
        checked(cudaFree(output));
        checked(cudaFree(device_admissions));
    }
    checked(cudaStreamDestroy(stream));
    std::cout << "complete\n";
    return 0;
}
