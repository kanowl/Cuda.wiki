
### # 1. ir a la página principal de colab: 

 https://colab.research.google.com

###  2. cambiar el entorno de ejecución:


en la pestaña entorno de ejecución, cambiar tipo de entorno de ejecución, y en la opción de Acelerador por Hardware seleccionar GPU

###  3. desinstalar las versiones anteriores de CUDA

!apt-get --purge remove cuda nvidia* libnvidia-*
!dpkg -l | grep cuda- | awk '{print $2}' | xargs -n1 dpkg --purge
!apt-get remove cuda-*
!apt autoremove
!apt-get update


### 4 Instalar CUDA version 9: en la consola ingresar los siguientes comandos:

!wget https://developer.nvidia.com/compute/cuda/9.2/Prod/local_installers/cuda-repo-ubuntu1604-9-2-local_9.2.88-1_amd64 -O cuda-repo-ubuntu1604-9-2-local_9.2.88-1_amd64.deb

!dpkg -i cuda-repo-ubuntu1604-9-2-local_9.2.88-1_amd64.deb

!apt-key add /var/cuda-repo-9-2-local/7fa2af80.pub

!apt-get update

!apt-get install cuda-9.2

### 5. Verificar la instalación realizada

!nvcc --version

### Como resultado se debe tener algo similar a continuación:

vcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2018 NVIDIA Corporation
Built on Wed_Apr_11_23:16:29_CDT_2018
Cuda compilation tools, release 9.2, V9.2.88

### 6. Instalar Plugin para ejecutar y correr el compilador de Nvidia (nvcc) en el notebook de colab

!pip install git+git://github.com/andreinechaev/nvcc4jupyter.git


### 7. Cargar la extension usando el siguiente comando:

%load_ext nvcc_plugin

### 8. Ejecutar el código dado a continuación:


%%cu

/****** Hello World Cuda *******/

#include <stdio.h>

#include <math.h>

#include <cuda_runtime.h>

#define BLOCKSPERGRID  512

#define NUMTHREADS 8192

#define ITERATIONS 16e09

/*****************************************************************************
/*kernel
*****************************************************************************/


__global__ void HolaMundo()
{   
     printf("Hello thread \n");
    
   
}


/******************************************************************************/


int main()
{   
    int blocksPerGrid, threadsPerBlock, i, size;
    long int iterations;
    int totalThreads;
    double *h_pitotal, *d_pitotal;
    
    blocksPerGrid = BLOCKSPERGRID;
    cudaError_t err = cudaSuccess;

    size = sizeof(double)*NUMTHREADS;
    h_pitotal = (double *)malloc(size);
 
    // Lanzar KERNEL
    threadsPerBlock = NUMTHREADS/blocksPerGrid;
    totalThreads = blocksPerGrid * threadsPerBlock;
    iterations = ITERATIONS;
    printf("CUDA kernel launch with %d blocks of %d threads Total: %i       \n", blocksPerGrid, threadsPerBlock, totalThreads  );
    HolaMundo<<<1, 1>>>();
  
    // Free host memory
    free(h_pitotal);
    err = cudaDeviceReset();
   
    return 0;
}