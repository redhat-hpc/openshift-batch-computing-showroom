# Workload & Distributed Software Research for OpenShift Batch Computing Showroom

Research compiled August 2026. Covers potential workloads for teaching and demonstrating the workshop topics (Kueue, coscheduling, Multikueue, KubeFlow Training Operator, Spark, Ray, Slurm, Flux).

---

## Quick Reference: Top Recommendations

| Workload | Category | GPU? | Container Ready? | Best Workshop Fit |
|----------|----------|------|-------------------|-------------------|
| Monte Carlo Option Pricing | FSI / Parallel | No | Build from UBI9 + numpy | Kueue IndexedJob, parameter sweeps |
| PyTorch MNIST (distributed) | ML Training | No | `kubeflowkatib/pytorch-mnist:v0.17.0` | KubeFlow Training Operator |
| HPL (Linpack) | HPC Benchmark | No | `siriuskoan/hpl:latest` | MPI Operator, Kueue |
| OSU Micro-Benchmarks | MPI Performance | No | `ghcr.io/stackhpc/mpitests-container:main` | MPI Operator, Flux Operator |
| llama.cpp (inference) | LLM Inference | No | `ghcr.io/ggml-org/llama.cpp:server` | Mixed workload demo with Kueue |
| LAMMPS | Molecular Dynamics | No | `ghcr.io/rse-ops/lammps:flux-sched-focal-v0.24.0` | Already in Flux section |
| BLAST query splitting | Bioinformatics | No | `ncbi/blast` | IndexedJob parallel search |

---

## 1. FSI Workloads: Monte Carlo Simulations

### Monte Carlo Option Pricing (Black-Scholes) -- PRIMARY RECOMMENDATION

The core FSI demo workload. Prices European call options via Monte Carlo simulation. Embarrassingly parallel, CPU-only, directly maps to what FSI firms run on their grids.

**Why it's ideal:**
- ~50 lines of Python with only `numpy` dependency
- Trivially parallelizable via Kubernetes IndexedJob (`JOB_COMPLETION_INDEX` as random seed)
- Each pod runs N/total_pods iterations independently
- Results aggregate via pod logs or shared PVC
- FSI audiences immediately recognize this as "what we do on our grids"
- FINOS validated this migration pattern at their April 2026 Toronto workshop

**Ready-to-use source material:**
- TengWeiHsu gist: https://gist.github.com/TengWeiHsu/3d72f1593b03dbcb5bf320b622b3a751 (~45 lines, numpy only)
- QuantEcon tutorial: https://intro.quantecon.org/monte_carlo.html (textbook quality, vectorized version does 10M paths in 3.63ms)
- sverma13/monte-carlo-var: https://github.com/sverma13/monte-carlo-var (VaR/CVaR with bundled TSLA.csv, no internet needed)

**Red Hat reference:** Existing blog demonstrating Monte Carlo on ROSA with AVX-512 acceleration + Prometheus/Grafana integration. Source: https://github.com/rdoxenham/avx512-grafana

**Azure ARO FSI reference architecture:** https://learn.microsoft.com/en-us/azure/architecture/reference-architectures/containers/aro/azure-redhat-openshift-financial-services-workloads

**Container:** Build from `registry.access.redhat.com/ubi9/python-312:latest` with `pip install numpy`. Runs as non-root (OpenShift compatible).

**Resources:** 1 CPU, 512Mi per pod. Runtime: seconds to minutes depending on iteration count.

**Workshop integration points:**
- **Kueue:** Add queue label for admission control, demonstrate priority/preemption with competing simulations
- **Coscheduling:** Gang schedule all simulation pods together
- **Multikueue:** Dispatch simulation across clusters
- **IndexedJob pattern:** Direct translation of LSF `$LSB_JOBINDEX` / PBS `$PBS_ARRAY_INDEX`

### Monte Carlo Pi Estimation -- WARM-UP EXERCISE

Classic embarrassingly parallel workload. Each pod estimates pi using random sampling. Scale completions from 5 to 50 and observe convergence.

**Resources:** 1 CPU, 256Mi per pod. Runtime: 5-15 seconds. Uses `python:3.11-slim`.

### Monte Carlo Value at Risk (VaR) -- ADVANCED VARIANT

Same Monte Carlo engine applied to portfolio risk assessment. Simulates thousands of future portfolio values using Geometric Brownian Motion, calculates VaR at a confidence level. More compelling for FSI audiences than pi estimation.

**AWS Batch example (easily adapted to K8s):** https://github.com/aws-samples/optimize-your-monte-carlo-simulations-using-aws-batch

---

## 2. HPC Benchmarks

### HPL (High Performance Linpack) -- THE TOP500 BENCHMARK

**Best container:** `siriuskoan/hpl:latest` (278 MB, Debian trixie-slim, OpenMPI + OpenBLAS, HPL 2.3 pre-compiled)
- Complete MPIJob manifests provided
- Full tutorial: https://blog.siriuskoan.one/posts/running-mpi-program-on-kubernetes-use-hpl-as-example/

**Operator integration:**
- MPI Operator: primary path, complete MPIJob manifest available
- Kueue: add label `kueue.x-k8s.io/queue-name: user-queue`
- Volcano: also has complete manifests

**Small-scale config:** 4 workers, 1 CPU each, tiny problem sizes (N < 1000) complete in seconds. HPL.dat injected via ConfigMap.

**OpenShift notes:** Requires `anyuid` SCC. DNS timing can cause initial launcher CrashLoopBackoff.

**Workshop value:** Iconic -- "run the TOP500 benchmark on your OpenShift cluster." Produces a single FLOPS number. Good quick exercise but not visually rich.

### HPCG (High Performance Conjugate Gradients)

**Container situation:** No good CPU-only pre-built image exists on x86. NVIDIA's `nvcr.io/nvidia/hpc-benchmarks:26.02` is GPU-only on x86. Must build from source: https://github.com/hpcg-benchmark/hpcg

**Small-scale:** Use `--nx=104 --ny=104 --nz=104 --rt=60` (60-second run). ~2 GB RAM per process.

**Academic finding:** ~13% overhead for HPCG on Kubernetes vs bare metal (higher than HPL due to memory/network sensitivity). Source: https://www.mdpi.com/2079-9292/13/13/2651

**Workshop assessment:** Skip unless you want to build a custom image. The lack of pre-built CPU containers makes it impractical for a workshop.

### OSU Micro-Benchmarks -- MPI NETWORK PERFORMANCE

**Best container:** `ghcr.io/stackhpc/mpitests-container:main` (RockyLinux 8, includes both Intel MPI Benchmarks and OSU Micro-Benchmarks, multiple MPI implementations)

**Key tests:**

| Test | Category | What it measures | Processes needed |
|------|----------|-----------------|-----------------|
| `osu_latency` | pt2pt | Ping-pong latency | 2 |
| `osu_bw` | pt2pt | Unidirectional bandwidth | 2 |
| `osu_bibw` | pt2pt | Bidirectional bandwidth | 2 |
| `osu_allreduce` | collective | MPI_Allreduce latency | 2+ |

**Resources:** 1 CPU, 512Mi-1Gi per worker pod. Runs in seconds.

**Red Hat reference:** PSAP team ran OSU on OpenShift 4.5.7, comparing SDN vs Multus vs hostNetwork. Multus/hostNetwork matched bare-metal. Blog: https://www.redhat.com/en/blog/demonstrating-performance-capabilities-of-red-hat-openshift-for-running-scientific-hpc-workloads

**Flux Operator integration:** Ready-to-use MiniCluster example: `flux run -N 2 -n 2 /opt/osu-benchmark/build.openmpi/mpi/pt2pt/osu_latency`

**Workshop value:** Directly answers the question HPC users always ask: "How does MPI perform on Kubernetes?" Fast, lightweight, quantitative.

### NAS Parallel Benchmarks (NPB)

**Best container:** `registry.k8s.io/e2e-test-images/node-perf/npb-ep:1.3` (from the Kubernetes project itself, NPB 3.4.3, EP Class D)

**Best kernels for demos:**

| Kernel | Tests | MPI? | Class A runtime |
|--------|-------|------|-----------------|
| EP | Embarrassingly Parallel | Yes | Seconds |
| CG | Conjugate Gradient (sparse matrix) | Yes | Seconds |
| FT | Fast Fourier Transform | Yes | Seconds-minutes |

**Workshop value:** Good. EP Class A as a simple K8s Job, CG/FT as MPIJob. Number of MPI processes must be a power of 2.

### STREAM Benchmark (Memory Bandwidth)

**Container:** Must build. Simple Dockerfile:
```dockerfile
FROM gcc:14
RUN wget https://www.cs.virginia.edu/stream/FTP/Code/stream.c -O /stream.c && \
    gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 /stream.c -o /stream -lm
ENTRYPOINT ["/stream"]
```

**Single-node, no MPI.** Runs as a plain K8s Job. Good for demonstrating NUMA/topology concepts (CPU Manager static policy, Topology Manager).

**Resources:** 1-8 cores, ~4 Gi memory. No network requirements.

**Workshop value:** Moderate. Good for advanced topology discussion but not a parallel computing demo.

---

## 3. Small-Scale LLM Training

### llm.c by Karpathy -- NOT RECOMMENDED FOR WORKSHOP

- CPU path exists (`train_gpt2.c`) but is single-node only, no MPI
- Distributed path requires GPUs + NCCL
- No container images available, no Dockerfile in repo
- CPU demo: ~1.3s/step x 40 steps = ~1 minute for a toy demo with no meaningful training

**Verdict:** Educational code to read, not practical for a hands-on workshop exercise.

### nanoGPT by Karpathy -- POSSIBLE BUT EFFORT-HEAVY

- PyTorch DDP via `torchrun`, supports multi-node
- CPU support with `--device=cpu --compile=False` and reduced model (`n_layer=4, n_head=4, n_embd=128`)
- ~3 minutes for small character-level Shakespeare model on CPU
- Needs custom container image + code patch for `gloo` backend (defaults to `nccl`)

**Verdict:** Possible but requires custom image build and code modification. Better options exist.

### PyTorch MNIST Distributed -- RECOMMENDED (ALREADY IN WORKSHOP)

**Container:** `docker.io/kubeflowkatib/pytorch-mnist:v0.17.0` (CPU variant: `kubeflowkatib/pytorch-mnist-cpu:latest`)

- Pre-built images, simple YAML, already in workshop's KubeFlow Training Operator section
- Auto-detects CPU, uses `gloo` backend
- Trains CNN on MNIST handwritten digits (60K training images)
- Training Operator configures `torchrun` automatically
- 5-10 minutes for 10 epochs on CPU

**Workshop manifest (already exists in your kubeflow-training-operator.adoc):**
```yaml
apiVersion: kubeflow.org/v2alpha1
kind: TrainJob
metadata:
  name: pytorch-distributed-demo
spec:
  runtimeRef:
    name: torch-distributed
  trainer:
    image: docker.io/kubeflowkatib/pytorch-mnist:v0.17.0
    numNodes: 4
    resourcesPerNode:
      requests:
        cpu: "1"
        memory: "2Gi"
```

### Hugging Face Accelerate -- OPTIONAL ADVANCED

- Adds distributed training to any PyTorch script with ~5 lines
- CPU distributed via Intel oneCCL backend
- Adds build complexity (Intel oneAPI dependency)
- Better as an optional exercise showing the HF ecosystem

### DeepSpeed -- SKIP

GPU-centric. CPU support is "offloading" (moving optimizer states to CPU RAM to save GPU memory), not CPU compute. Too complex for workshop environments.

---

## 4. Mixed Workloads: Inference + Training Simultaneously

### Kueue Mixed Workload Architecture

Kueue natively supports managing inference Deployments alongside training Jobs through **pod integration**:

```yaml
apiVersion: config.kueue.x-k8s.io/v1beta1
kind: Configuration
integrations:
  frameworks:
  - "batch/job"
  - "pod"          # Enables Deployment/StatefulSet management
```

**Key mechanisms:**
- **Cohorts:** Group ClusterQueues that share unused resources
- **Borrowing/Lending:** Training uses spare inference capacity (and vice versa)
- **Priority-based preemption:** Inference preempts training when demand spikes
- **Fair sharing:** Weighted shares prevent monopolization

**Example configuration:**
```yaml
# Inference queue: 4 CPU guaranteed, can borrow 4 more from training
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: inference-cq
spec:
  cohort: ml-platform
  preemption:
    reclaimWithinCohort: Any
    borrowWithinCohort:
      policy: LowerPriority
  resourceGroups:
  - coveredResources: ["cpu", "memory"]
    flavors:
    - name: default-flavor
      resources:
      - name: "cpu"
        nominalQuota: 4
        borrowingLimit: 4

# Training queue: 8 CPU guaranteed, lends up to 4
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: training-cq
spec:
  cohort: ml-platform
  preemption:
    reclaimWithinCohort: LowerPriority
  resourceGroups:
  - coveredResources: ["cpu", "memory"]
    flavors:
    - name: default-flavor
      resources:
      - name: "cpu"
        nominalQuota: 8
        lendingLimit: 4
```

### CPU-Only Inference Options

| Solution | Container Image | Min RAM | Deploy Complexity | Workshop Fit |
|----------|----------------|---------|-------------------|-------------|
| **llama.cpp** | `ghcr.io/ggml-org/llama.cpp:server` | ~1-2 GB | Low | Excellent |
| **Ollama** | `ollama/ollama` | ~2-4 GB | Very Low | Good |
| **OpenVINO Model Server** | `registry.connect.redhat.com/intel/openvino-model-server` | ~512 MB | Low-Medium | Good (Red Hat certified) |
| **vLLM (CPU)** | `quay.io/rh-aiservices-bu/vllm-cpu-openai-ubi9` | ~8-16 GB | Medium | Fair (needs AVX-512) |

**llama.cpp is the top pick:**
- Purpose-built for CPU inference
- Smallest models: Qwen3-0.6B (~1.2 GB), TinyLlama-1.1B (~2 GB) at Q4 quantization
- OpenAI-compatible API server
- K8s SIG has an official example using LeaderWorkerSet: https://lws.sigs.k8s.io/docs/examples/llamacpp/
- No AVX-512 required (works with AVX2)

**vLLM on CPU (Red Hat-specific):**
- Blog: https://developers.redhat.com/articles/2025/06/17/how-run-vllm-cpus-openshift-gpu-free-inference
- Container: `quay.io/rh-aiservices-bu/vllm-cpu-openai-ubi9`
- Kustomize overlay: https://github.com/rh-aiservices-bu/llm-on-openshift/blob/main/llm-servers/vllm/cpu/README.md
- CAVEAT: Requires AVX-512 CPUs, needs 8-16 GB RAM

### Recommended Mixed Workload Demo Scenario

**"Mixed ML Workloads with Kueue" exercise** (builds on existing Kueue exercises):

1. Submit a training Job (parallelism: 6, 1 CPU each, sleep 300) -- fills training CQ
2. Training borrows 2 CPU from idle inference CQ
3. Deploy inference service (4 replicas, high priority) -- Kueue reclaims borrowed resources, preempts training
4. Scale inference down to 1 replica -- training resumes

This works CPU-only with `ubi-minimal` containers, or optionally replace inference with llama.cpp serving a tiny quantized model for visual impact.

**Existing reference demos:**
- GKE Mixed Workloads Tutorial (gold standard): https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/mixed-workloads
- AI-on-OpenShift Kueue Preemption Demo: https://ai-on-openshift.io/odh-rhoai/kueue-preemption/readme/
- RHOAI Platform Foundation Bootcamp Lab: https://redhat-ai-services.github.io/rhoai-platform-foundation-bootcamp-instructions/modules/95_kueue_fair_sharing.html

### Ray Serve + RayJob Coexistence

RayService (persistent inference) and RayJob (ephemeral batch) create separate RayClusters. Both integrate with Kueue for admission control.

**Minimum resources for CPU-only Ray mixed demo:** ~6 CPU, ~10 Gi memory total.

**Key Ray sources:**
- Tame Ray Workloads on OpenShift AI with KubeRay and Kueue: https://developers.redhat.com/articles/2025/12/03/tame-ray-workloads-openshift-ai-kuberay-and-kueue
- Gang scheduling with RayJob and Kueue: https://docs.ray.io/en/latest/cluster/kubernetes/examples/rayjob-kueue-gang-scheduling.html

---

## 5. Scientific Computing Workloads

### LAMMPS -- ALREADY IN WORKSHOP

Already in the Flux Operator section (Exercise 2). Image: `ghcr.io/rse-ops/lammps:flux-sched-focal-v0.24.0`. The ReaxFF HNS benchmark runs in seconds to minutes.

**New finding:** Kubeflow Trainer now has Flux integration for LAMMPS:
```
kubectl apply --server-side -f https://raw.githubusercontent.com/kubeflow/trainer/refs/heads/master/examples/flux/flux-runtime.yaml
kubectl apply -f https://raw.githubusercontent.com/kubeflow/trainer/refs/heads/master/examples/flux/lammps-train-job.yaml
```

### OpenFOAM -- HIGH VISUAL WOW FACTOR

**Existing OpenShift demo:** https://github.com/OpenShiftDemos/kubeflow-mpi-openfoam
**Red Hat blog:** https://www.redhat.com/en/blog/how-to-use-kubeflow-and-the-mpi-operator-on-openshift
**Image:** `quay.io/openshiftdemos/kubeflow-mpi-openfoam`

**Benchmarks:**
- damBreak (dam collapse): 4 MPI processes, ~13 min. Produces visual animations.
- motorbike (external aerodynamics): 12 MPI processes, ~8-20 min.

**Caveats:** Requires RWX storage (ODF/CephFS) and `anyuid` SCC.

### Pi-WRF (Weather Simulation)

**Image:** `ncar/pi-wrf` on Docker Hub
**Repo:** https://github.com/NCAR/pi-wrf
**Teaching resources:** https://ncar.github.io/piwrf-teachingbox/pages/about.html

Purpose-built for education. Runs on a Raspberry Pi 4 (quad-core, 2 GB RAM). Uses Jupyter notebooks. Real numerical weather prediction with built-in visualization. Published in Bulletin of the American Meteorological Society.

### BLAST (Bioinformatics)

**Image:** `ncbi/blast` (official, well-maintained)

Split a FASTA query file into N chunks, launch N IndexedJobs, each searches the full database. FDA study found query splitting dramatically outperforms database splitting.

**Small databases for demos:** SwissProt (~300 MB compressed). 1-4 CPU, 2-4 GB RAM per Job.

---

## 6. Key Red Hat / OpenShift Resources Found

### Blog Posts
- [Demonstrating Performance of OpenShift for HPC](https://www.redhat.com/en/blog/demonstrating-performance-capabilities-of-red-hat-openshift-for-running-scientific-hpc-workloads) -- GROMACS, SPECFEM3D, MPI Microbenchmarks, within 2-12% of bare metal
- [Kubeflow and MPI Operator on OpenShift](https://www.redhat.com/en/blog/how-to-use-kubeflow-and-the-mpi-operator-on-openshift) -- OpenFOAM on OCP 4.9
- [MPI and OpenFOAM with OpenShift Pipelines](https://www.redhat.com/en/blog/a-guide-to-kubeflow-mpi-and-openfoam-with-openshift-pipelines) -- Adds Tekton
- [HPC Workloads with OpenShift + Lustre](https://www.redhat.com/en/blog/running-hpc-workloads-with-red-hat-openshift-using-mpi-and-lustre-filesystem) (2025)
- [Red Hat Build of Kueue for OpenShift](https://www.redhat.com/en/blog/openshift-joining-kueue) (GA, Nov 2025)
- [Efficient Scheduling with Kueue](https://www.redhat.com/en/blog/behind-queues-how-kueue-reimagines-scheduling-red-hat-openshift) (Nov 2025)
- [Gang autoscaling on OpenShift with Kueue](https://developers.redhat.com/articles/2026/06/08/gang-autoscaling-openshift-kueue-and-provisionrequest) (June 2026)
- [Red Hat Build of Kueue 1.3](https://developers.redhat.com/articles/2026/04/16/red-hat-build-kueue-1-3-batch-workload-kubernetes) (April 2026)
- [Slurm on OpenShift with Slinky](https://developers.redhat.com/articles/2026/03/10/how-run-slurm-workloads-openshift-slinky-operator) (March 2026)
- [vLLM on CPUs with OpenShift](https://developers.redhat.com/articles/2025/06/17/how-run-vllm-cpus-openshift-gpu-free-inference)
- [Improve GPU Utilization with Kueue in OpenShift AI](https://developers.redhat.com/articles/2025/05/22/improve-gpu-utilization-kueue-openshift-ai)
- [Tame Ray Workloads with KubeRay and Kueue](https://developers.redhat.com/articles/2025/12/03/tame-ray-workloads-openshift-ai-kuberay-and-kueue)

### GitHub Repos
- https://github.com/kubeflow/mpi-operator -- MPI Operator
- https://github.com/OpenShiftDemos/kubeflow-mpi-openfoam -- OpenFOAM on OpenShift
- https://github.com/converged-computing/flux-apps-helm -- Helm charts for AMG2023, Kripke, LAMMPS, Laghos, MiniFE, STREAM, OSU Benchmarks
- https://github.com/SiriusKoan/hpc-benchmarks-container -- HPL with complete K8s manifests
- https://github.com/stackhpc/mpitests-container -- OSU + IMB benchmarks
- https://github.com/cloud-bulldozer/benchmark-operator -- Ripsaw (uperf, iperf3, fio, sysbench for OCP)
- https://github.com/rdoxenham/avx512-grafana -- Monte Carlo on ROSA with AVX-512

### Docs
- Red Hat Kueue docs: https://docs.redhat.com/en/documentation/openshift_container_platform/4.22/html/ai_workloads/red-hat-build-of-kueue
- OpenShift HPC product page: https://www.redhat.com/en/technologies/cloud-computing/openshift/high-performance-computing

### Conference Talks
- DevConf.CZ 2021: "Benchmarking HPC workloads on OpenShift" https://www.youtube.com/watch?v=Mo_vC-xeg_k

---

## 7. Suggested Exercise Progression for Workshop

### Phase 1: Embarrassingly Parallel (Kueue section)
1. **Monte Carlo Pi** -- IndexedJob, 5-50 completions, convergence demo
2. **Monte Carlo Option Pricing** -- ConfigMap parameter sweep, FSI use case

### Phase 2: MPI Workloads (Coscheduling / Flux sections)
3. **OSU Micro-Benchmarks** -- MPI latency/bandwidth measurement
4. **HPL** -- TOP500 benchmark via MPIJob
5. **LAMMPS** -- already in Flux section

### Phase 3: Distributed ML Training (KubeFlow Training Operator section)
6. **PyTorch MNIST** -- already in workshop
7. **MPI Pi calculation** -- already in workshop (`mpioperator/mpi-pi:latest`)

### Phase 4: Mixed Workloads (Advanced Kueue section)
8. **Inference + Training with Kueue** -- llama.cpp inference competing with training Jobs, borrowing/preemption demo

### Phase 5: Visual / Domain-Specific (Optional)
9. **OpenFOAM damBreak** -- CFD with visual output
10. **Pi-WRF** -- Weather simulation with Jupyter
11. **BLAST** -- Bioinformatics parallel search

---

## 8. API Version Notes

- **Kueue:** Upstream transitioning from `v1beta1` to `v1beta2`. Your workshop uses `v1beta1`. The `v1beta2` API introduces `Cohort` as a first-class CRD. Check installed version.
- **KubeFlow Training Operator v2:** API is `kubeflow.org/v2alpha1`, actively being developed.
- **NPB MPI jobs:** Number of MPI processes often must be a power of 2.
