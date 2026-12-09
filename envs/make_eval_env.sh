#!/bin/bash
# Evaluation env (scib 1.1.7 incl. kBET via R and iLISI via a locally compiled knn_graph), all inside CENTIGRAPH_ROOT.
N=${CENTIGRAPH_ROOT:?set CENTIGRAPH_ROOT}
export MAMBA_ROOT_PREFIX=$N/tools/micromamba/root TMPDIR=$N/tmp XDG_CACHE_HOME=$N/cache PIP_CACHE_DIR=$N/cache/pip
MM=$N/tools/micromamba/bin/micromamba            # curl -sL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
$MM create -y -p $N/envs/eval -c conda-forge -c bioconda python=3.11 r-base=4.3 r-remotes r-fnn r-ggplot2 r-cluster r-mass \
   rpy2 gxx_linux-64 scanpy anndata leidenalg python-igraph numpy pandas pyarrow scikit-learn
$N/envs/eval/bin/pip install -q scib==1.1.7 scgraph-eval 'anndata2ri<1.4'
R_LIBS_USER=$N/envs/eval/lib/R/library $N/envs/eval/bin/Rscript -e 'remotes::install_github("theislab/kBET", upgrade="never", lib=.libPaths()[1])'
# scib ships a knn_graph.o built against a newer glibc than this server's; rebuild it with the env's compiler
D=$N/envs/eval/lib/python3.11/site-packages/scib/knn_graph
$N/envs/eval/bin/x86_64-conda-linux-gnu-g++ -std=c++11 -O3 $D/knn_graph.cpp -o $D/knn_graph.o -fopenmp -Wl,-rpath,$N/envs/eval/lib
# use: export R_HOME=$N/envs/eval/lib/R PATH=$N/envs/eval/bin:$PATH
