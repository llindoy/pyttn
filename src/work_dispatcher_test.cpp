#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <common/work_dispatcher.hpp>
#include <linalg/linalg.hpp>

int main()
{
    const auto require = [](bool condition, const char *message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    };

    using backend = linalg::blas_backend;
    using size_type = typename linalg::traits<backend>::size_type;

    std::vector<size_type> workers(17, size_type(0));
    ttns::dispatch_work_items<backend>(workers.size(), 4, 2,
        [&](size_type i, size_type worker)
        {
            ++workers[i];
            require(worker >= 8 && worker < 12, "worker-group offset mismatch");
        });
    for (const auto count : workers)
    {
        require(count == 1, "work item was not executed exactly once");
    }

    size_type calls = 0;
    ttns::dispatch_work_items<backend>(0, 4, 3,
        [&](size_type, size_type) { ++calls; });
    require(calls == 0, "empty dispatch invoked callable");

    size_type single_worker = 0;
    ttns::dispatch_work_items<backend>(1, 8, 3,
        [&](size_type, size_type worker) { single_worker = worker; });
    require(single_worker == 24, "single-item worker offset mismatch");

    size_type zero_thread_worker = 0;
    ttns::dispatch_work_items<backend>(1, 0, 2,
        [&](size_type, size_type worker) { zero_thread_worker = worker; });
    require(zero_thread_worker == 2, "zero-thread clamp mismatch");

    bool caught = false;
    try
    {
        ttns::dispatch_work_items<backend>(16, 4, 0,
            [&](size_type i, size_type)
            {
                if (i == 5)
                {
                    throw std::runtime_error("dispatcher test exception");
                }
            });
    }
    catch (const std::runtime_error &)
    {
        caught = true;
    }
    require(caught, "dispatcher did not rethrow worker exception");

    return 0;
}
