#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cstdlib>
#include <ctime>
#include <hip/hip_runtime.h>
#include "hip/hip_runtime.h"
#include <hip/hip_runtime_api.h>
#include <mpi.h>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <sys/time.h>
#include <sys/times.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#define NDIM 2
#define DIRECTION_NUM 9
#define GPU_NUM 1
#define GPU_BEGIN 0
#define MPICH_SKIP_MPICXX

using namespace std;

#define Pr 0.71


char ParaPath[30] = "Para/", FlowPath[30] = "Flow/";
char parapath[100], flowpath[100];
char monitorpath[100];


int keep_last_files = 0;


char init_file[256] = "";


const float rho_0 = 1.;
const float temp_0 = -0.5;
const float temp_1 = 0.5;

__host__ __device__ __forceinline__ int mod(int a, int b)
{
    return (a % b + b) % b;
}

void readFluidParameter(float &Ra, float &Ma, int &nx, int &ny,
                        int &tbegin, int &tend, double &postproc_intervall,
                        int &t_warm_up, int &downsample_factor)
{
    FILE *inpara;
    char dump[100];

    inpara = fopen(strcat(strcpy(parapath, ParaPath), "parameter.ini"), "r");

    printf("parameter file is %s \n", parapath);

    fscanf(inpara, "%s %s", dump, dump);

    fscanf(inpara, "%f %f", &Ra, &Ma);

    for (int i = 0; i < NDIM; i++)
    {
        fscanf(inpara, "%s", dump);
    }

    fscanf(inpara, "%d %d", &nx, &ny);

    fscanf(inpara, "%s %s %s %s", dump, dump, dump, dump);
    fscanf(inpara, "%d %d %lf %d", &tbegin, &tend, &postproc_intervall, &t_warm_up);

    char outdump[100];
    fscanf(inpara, "%s %s", dump, outdump);
    strcat(FlowPath, outdump);
    int a = mkdir(FlowPath, 0755);
    strcat(FlowPath, "/");

    char monitor_name[] = "monitor.dat";
    strcpy(monitorpath, FlowPath);
    strcat(monitorpath, monitor_name);

    int n_scan = fscanf(inpara, "%s %d", dump, &downsample_factor);
    if (n_scan != 2) {
        downsample_factor = 1;
        printf("  [compat] no downsample setting, default = %d\n", downsample_factor);
    } else {
        if (downsample_factor < 1) downsample_factor = 1;
        printf("  Downsample factor: %dx%d block average\n", downsample_factor, downsample_factor);
    }


    if (fscanf(inpara, "%s %d", dump, &keep_last_files) == 2) {
        if (keep_last_files < 0) keep_last_files = 0;
        printf("  Keep last %d frames\n", keep_last_files);
    } else {
        keep_last_files = 0;
    }


    {
        char tmpfile[256];
        init_file[0] = '\0';
        if (fscanf(inpara, "%s %s", dump, tmpfile) == 2) {
            strcpy(init_file, tmpfile);
            printf("  Initial field: %s\n", init_file);
        }
    }

    fclose(inpara);
}


void write_tecplot_data(int step, int postproc_intervall, int nx, int ny, float *u, float *v, float *T, int *geoD)
{
    int x, y;
    unsigned int yx;
    char tname1[30], tname2[30];
    int STEP = step / postproc_intervall;

    FILE *outdata2;

    sprintf(tname1, "%d%s", STEP, "T");
    strcat(strcpy(tname2, "thermal_"), tname1);
    strcpy(flowpath, FlowPath);
    strcat(strcat(flowpath, tname2), ".dat");
    printf("output file is %s \n", flowpath);

    outdata2 = fopen(flowpath, "wt");

    fprintf(outdata2, "Title = \" 2D Rayleigh-Bénard Field\" \n");
    fprintf(outdata2, "VARIABLES = \"x\", \"y\", \"u\", \"v\", \"T\", \"geoD\" \n");
    fprintf(outdata2, "ZONE I = %d, \t J = %d, \t F = POINT \n", nx, ny);
    for (y = 0; y < ny; y++)
    {
        for (x = 0; x < nx; x++)
        {
            yx = nx * y + x;
            fprintf(outdata2, "%d \t %d \t %f \t %f \t %f \t %d \n", x, y, u[yx], v[yx], T[yx], geoD[yx]);
        }
    }

    fclose(outdata2);
}


void write_data_binary(int step, int postproc_intervall,
                       int nx, int ny,
                       const float *u,
                       const float *v,
                       const float *T,
                       const int *geoD)
{
    int x, y;
    unsigned int k;
    char tname1[30], tname2[30];

    int STEP = step / postproc_intervall;

    FILE *fp;

    sprintf(tname1, "%d%s", STEP, "T");
    strcat(strcpy(tname2, "thermal_"), tname1);
    strcpy(flowpath, FlowPath);
    strcat(strcat(flowpath, tname2), ".bin");
    printf("output binary file is %s \n", flowpath);

    fp = fopen(flowpath, "wb");
    if (!fp)
    {
        perror("fopen binary output failed");
        return;
    }


    fwrite(&nx, sizeof(int), 1, fp);
    fwrite(&ny, sizeof(int), 1, fp);


    for (y = 0; y < ny; y++)
    {
        for (x = 0; x < nx; x++)
        {
            k = nx * y + x;

            fwrite(&u[k], sizeof(float), 1, fp);
            fwrite(&v[k], sizeof(float), 1, fp);
            fwrite(&T[k], sizeof(float), 1, fp);
            fwrite(&geoD[k], sizeof(int), 1, fp);
        }
    }

    fclose(fp);
}


void write_data_binary_downsampled(int file_id,
                                   int nx, int ny,
                                   const float *u,
                                   const float *v,
                                   const float *T,
                                   const int *geoD,
                                   int downsample_factor)
{
    const int D = downsample_factor;


    int out_nx = (nx - 2) / D + 2;
    int out_ny = (ny - 2) / D + 2;

    char tname1[30], tname2[30];
    sprintf(tname1, "%d%s", file_id, "T");
    strcat(strcpy(tname2, "thermal_"), tname1);

    strcpy(flowpath, FlowPath);
    strcat(strcat(flowpath, tname2), ".bin");
    printf("output binary file (downsampled %dx%d -> %dx%d, D=%d) is %s \n",
           nx, ny, out_nx, out_ny, D, flowpath);

    FILE *fp = fopen(flowpath, "wb");
    if (!fp) { perror("fopen downsampled failed"); return; }


    fwrite(&out_nx, sizeof(int), 1, fp);
    fwrite(&out_ny, sizeof(int), 1, fp);


    for (int oy = 0; oy < out_ny; oy++)
    {

        int sy_start, sy_end;
        if (oy == 0) {
            sy_start = 0; sy_end = 1;
        } else if (oy == out_ny - 1) {
            sy_start = ny - 1; sy_end = ny;
        } else {
            sy_start = 1 + (oy - 1) * D;
            sy_end = sy_start + D;
        }
        int sy_count = sy_end - sy_start;

        for (int ox = 0; ox < out_nx; ox++)
        {

            int sx_start, sx_end;
            if (ox == 0) {
                sx_start = 0; sx_end = 1;
            } else if (ox == out_nx - 1) {
                sx_start = nx - 1; sx_end = nx;
            } else {
                sx_start = 1 + (ox - 1) * D;
                sx_end = sx_start + D;
            }
            int sx_count = sx_end - sx_start;


            float sum_u = 0.0f, sum_v = 0.0f, sum_T = 0.0f;
            int sum_geoD = 0;
            int count = 0;

            for (int sy = sy_start; sy < sy_end; sy++)
            {
                for (int sx = sx_start; sx < sx_end; sx++)
                {
                    unsigned int k = nx * sy + sx;
                    sum_u += u[k];
                    sum_v += v[k];
                    sum_T += T[k];
                    if (geoD[k] != 0) sum_geoD++;
                    count++;
                }
            }

            float inv_cnt = 1.0f / (float)count;
            float avg_u = sum_u * inv_cnt;
            float avg_v = sum_v * inv_cnt;
            float avg_T = sum_T * inv_cnt;
            fwrite(&avg_u, sizeof(float), 1, fp);
            fwrite(&avg_v, sizeof(float), 1, fp);
            fwrite(&avg_T, sizeof(float), 1, fp);
            int avg_geoD = (sum_geoD > count / 2) ? 1 : 0;
            fwrite(&avg_geoD, sizeof(int), 1, fp);
        }
    }

    fclose(fp);
    printf("Downsampled save done: %dx%d -> %dx%d (%dx block avg)\n",
           nx, ny, out_nx, out_ny, D);
}


void ini_monitor_file()
{
    FILE *outdata;

    outdata = fopen(monitorpath, "at");

    fprintf(outdata, "step \t U_avg \t T_avg \t L_avg \t Nu_h \t Nu_c \t Nu_bulk \t v_1 \t v_2 \t v_3 \t v_4 \n");

    fclose(outdata);
}

void write_monitor_data(int step, int monitor_interval, int nx, int ny, float sumU, float sumT, float sumL, float sumVT, float sumNu_h, float sumNu_c, float *sample_v, int fluidNum, float alpha)
{

    float U_avg = 0.f, T_avg = 0.f, L_avg = 0.f;
    float Nu_h = 0.f, Nu_c = 0.f, Nu_bulk = 0.f;
    float v1, v2, v3, v4;

    U_avg = sqrt(sumU / fluidNum);
    T_avg = sumT / fluidNum;
    L_avg = sumL / fluidNum;
    Nu_bulk = 1. + sumVT * (ny - 1) / (fluidNum * alpha);

    Nu_h = sumNu_h * (ny - 1) / (ny - 2);
    Nu_c = sumNu_c * (ny - 1) / (ny - 2);

    v1 = sample_v[0];
    v2 = sample_v[1];
    v3 = sample_v[2];
    v4 = sample_v[3];


    FILE *outdata;

    outdata = fopen(monitorpath, "at");

    fprintf(outdata, "%d\t%e\t%e\t%e\t%e\t%e\t%e\t%e\t%e\t%e\t%e\n", step, U_avg, T_avg, L_avg, Nu_h, Nu_c, Nu_bulk, v1, v2, v3, v4);

    fclose(outdata);
}


__global__ void initf(int nx, int ny, int *pointx, int *pointy, float *f0_d, float *f1_d, float *g0_d, float *g1_d)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    unsigned int k = x + nx * y;
    unsigned int totalLatticeNum = nx * ny;

    if (x >= nx || y >= ny)
        return;

    f0_d[k] = f0_d[1 * totalLatticeNum + k] = f0_d[2 * totalLatticeNum + k] = f0_d[3 * totalLatticeNum + k] = f0_d[4 * totalLatticeNum + k] = f0_d[5 * totalLatticeNum + k] = f0_d[6 * totalLatticeNum + k] = f0_d[7 * totalLatticeNum + k] = f0_d[8 * totalLatticeNum + k] = 0.f;
    f1_d[k] = f1_d[1 * totalLatticeNum + k] = f1_d[2 * totalLatticeNum + k] = f1_d[3 * totalLatticeNum + k] = f1_d[4 * totalLatticeNum + k] = f1_d[5 * totalLatticeNum + k] = f1_d[6 * totalLatticeNum + k] = f1_d[7 * totalLatticeNum + k] = f1_d[8 * totalLatticeNum + k] = 0.f;

    float temp = temp_1 - (float)y / (float)(ny - 1);

    g0_d[k] = 0.f;
    g0_d[1 * totalLatticeNum + k] = g0_d[2 * totalLatticeNum + k] = g0_d[3 * totalLatticeNum + k] = g0_d[4 * totalLatticeNum + k] = 0.f;
    g0_d[5 * totalLatticeNum + k] = g0_d[6 * totalLatticeNum + k] = g0_d[7 * totalLatticeNum + k] = g0_d[8 * totalLatticeNum + k] = 0.f;
    g1_d[k] = g1_d[1 * totalLatticeNum + k] = g1_d[2 * totalLatticeNum + k] = g1_d[3 * totalLatticeNum + k] = g1_d[4 * totalLatticeNum + k] = g1_d[5 * totalLatticeNum + k] = g1_d[6 * totalLatticeNum + k] = g1_d[7 * totalLatticeNum + k] = g1_d[8 * totalLatticeNum + k] = 0.f;
    pointx[k] = x;
    pointy[k] = y;
}


__global__ void init_from_field(int nx, int ny, const float *u0, const float *v0, const float *T0,
                                int *pointx, int *pointy, float *f0_d, float *f1_d,
                                float *g0_d, float *g1_d)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    if (x >= nx || y >= ny)
        return;
    unsigned int k = x + nx * y;
    unsigned int totalLatticeNum = nx * ny;

    float vx, vy, temp;
    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        vx = 0.f;
        vy = 0.f;
        temp = temp_1 - (float)y / (float)(ny - 1);
    } else {
        vx = u0[k];
        vy = v0[k];
        temp = T0[k];
    }

    float nodeRho = rho_0;
    float square = 1.5f * (vx * vx + vy * vy);
    float product;
    float fe0, fe1, fe2, fe3, fe4, fe5, fe6, fe7, fe8;
    float ge0, ge1, ge2, ge3, ge4, ge5, ge6, ge7, ge8;

    fe0 = 4.f / 9.f * nodeRho + 4.f / 9.f * rho_0 * (-square);
    fe1 = 1.f / 9.f * nodeRho + 1.f / 9.f * rho_0 * (3.f * vx + 4.5f * vx * vx - square);
    fe3 = 1.f / 9.f * nodeRho + 1.f / 9.f * rho_0 * (-3.f * vx + 4.5f * vx * vx - square);
    fe2 = 1.f / 9.f * nodeRho + 1.f / 9.f * rho_0 * (3.f * vy + 4.5f * vy * vy - square);
    fe4 = 1.f / 9.f * nodeRho + 1.f / 9.f * rho_0 * (-3.f * vy + 4.5f * vy * vy - square);
    product = vx + vy;
    fe5 = 1.f / 36.f * nodeRho + 1.f / 36.f * rho_0 * (3.f * product + 4.5f * product * product - square);
    fe7 = 1.f / 36.f * nodeRho + 1.f / 36.f * rho_0 * (-3.f * product + 4.5f * product * product - square);
    product = -vx + vy;
    fe6 = 1.f / 36.f * nodeRho + 1.f / 36.f * rho_0 * (3.f * product + 4.5f * product * product - square);
    fe8 = 1.f / 36.f * nodeRho + 1.f / 36.f * rho_0 * (-3.f * product + 4.5f * product * product - square);

    ge0 = 4.f / 9.f * temp * (1.f - square);
    ge1 = 1.f / 9.f * temp * (1.f + 3.f * vx + 4.5f * vx * vx - square);
    ge3 = ge1 - 6.f * 1.f / 9.f * vx * temp;
    ge2 = 1.f / 9.f * temp * (1.f + 3.f * vy + 4.5f * vy * vy - square);
    ge4 = ge2 - 6.f * 1.f / 9.f * vy * temp;
    product = vx + vy;
    ge5 = 1.f / 36.f * temp * (1.f + 3.f * product + 4.5f * product * product - square);
    ge7 = ge5 - 6.f * 1.f / 36.f * product * temp;
    product = -vx + vy;
    ge6 = 1.f / 36.f * temp * (1.f + 3.f * product + 4.5f * product * product - square);
    ge8 = ge6 - 6.f * 1.f / 36.f * product * temp;

    f0_d[0 * totalLatticeNum + k] = f1_d[0 * totalLatticeNum + k] = fe0;
    f0_d[1 * totalLatticeNum + k] = f1_d[1 * totalLatticeNum + k] = fe1;
    f0_d[2 * totalLatticeNum + k] = f1_d[2 * totalLatticeNum + k] = fe2;
    f0_d[3 * totalLatticeNum + k] = f1_d[3 * totalLatticeNum + k] = fe3;
    f0_d[4 * totalLatticeNum + k] = f1_d[4 * totalLatticeNum + k] = fe4;
    f0_d[5 * totalLatticeNum + k] = f1_d[5 * totalLatticeNum + k] = fe5;
    f0_d[6 * totalLatticeNum + k] = f1_d[6 * totalLatticeNum + k] = fe6;
    f0_d[7 * totalLatticeNum + k] = f1_d[7 * totalLatticeNum + k] = fe7;
    f0_d[8 * totalLatticeNum + k] = f1_d[8 * totalLatticeNum + k] = fe8;

    g0_d[0 * totalLatticeNum + k] = g1_d[0 * totalLatticeNum + k] = ge0;
    g0_d[1 * totalLatticeNum + k] = g1_d[1 * totalLatticeNum + k] = ge1;
    g0_d[2 * totalLatticeNum + k] = g1_d[2 * totalLatticeNum + k] = ge2;
    g0_d[3 * totalLatticeNum + k] = g1_d[3 * totalLatticeNum + k] = ge3;
    g0_d[4 * totalLatticeNum + k] = g1_d[4 * totalLatticeNum + k] = ge4;
    g0_d[5 * totalLatticeNum + k] = g1_d[5 * totalLatticeNum + k] = ge5;
    g0_d[6 * totalLatticeNum + k] = g1_d[6 * totalLatticeNum + k] = ge6;
    g0_d[7 * totalLatticeNum + k] = g1_d[7 * totalLatticeNum + k] = ge7;
    g0_d[8 * totalLatticeNum + k] = g1_d[8 * totalLatticeNum + k] = ge8;

    pointx[k] = x;
    pointy[k] = y;
}


__global__ void LBMeshing(int nx, int ny, int *pointx, int *pointy, int *geoD)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    unsigned int k = x + nx * y;

    if (x >= nx || y >= ny)
        return;
    geoD[k] = 0;

    if (pointx[k] == 0 || pointx[k] == nx - 1 || pointy[k] == 0 || pointy[k] == ny - 1)
    {
        geoD[k] = 1;
    }
}


__global__ void LBCollisionStreaming(int nx, int ny, float tau, float tau_g, float G, int *pointx, int *pointy, int *geoD, float *f0_d, float *f1_d, float *g0_d, float *g1_d, float *rho, float *u, float *v, float *T, float *L)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    unsigned int k = x + nx * y;
    unsigned int totalLatticeNum = nx * ny;
    if (x >= nx || y >= ny)
    {
        return;
    }

    float nodeRho, vx, vy, temp, square, product, tau_inv, tau_g_inv, Fb;
    float f_eq0, f_eq1, f_eq2, f_eq3, f_eq4, f_eq5, f_eq6, f_eq7, f_eq8;

    float g_eq0, g_eq1, g_eq2, g_eq3, g_eq4, g_eq5, g_eq6, g_eq7, g_eq8;

    float F_IN_R, F_IN_E, F_IN_N, F_IN_W, F_IN_S, F_IN_NE, F_IN_NW, F_IN_SW, F_IN_SE;
    float G_IN_R, G_IN_E, G_IN_N, G_IN_W, G_IN_S, G_IN_NE, G_IN_NW, G_IN_SW, G_IN_SE;

    if (geoD[k] == 0)
    {
        F_IN_R = f0_d[k];
        F_IN_E = f0_d[1 * totalLatticeNum + k];
        F_IN_N = f0_d[2 * totalLatticeNum + k];
        F_IN_W = f0_d[3 * totalLatticeNum + k];
        F_IN_S = f0_d[4 * totalLatticeNum + k];
        F_IN_NE = f0_d[5 * totalLatticeNum + k];
        F_IN_NW = f0_d[6 * totalLatticeNum + k];
        F_IN_SW = f0_d[7 * totalLatticeNum + k];
        F_IN_SE = f0_d[8 * totalLatticeNum + k];

        G_IN_R = g0_d[k];
        G_IN_E = g0_d[1 * totalLatticeNum + k];
        G_IN_N = g0_d[2 * totalLatticeNum + k];
        G_IN_W = g0_d[3 * totalLatticeNum + k];
        G_IN_S = g0_d[4 * totalLatticeNum + k];
        G_IN_NE = g0_d[5 * totalLatticeNum + k];
        G_IN_NW = g0_d[6 * totalLatticeNum + k];
        G_IN_SW = g0_d[7 * totalLatticeNum + k];
        G_IN_SE = g0_d[8 * totalLatticeNum + k];

        nodeRho = F_IN_R + F_IN_E + F_IN_N + F_IN_W + F_IN_S + F_IN_NE + F_IN_NW + F_IN_SW + F_IN_SE;
        temp = G_IN_R + G_IN_E + G_IN_N + G_IN_W + G_IN_S + G_IN_NE + G_IN_NW + G_IN_SW + G_IN_SE;

        Fb = rho_0 * G * (temp - 0.5 * (temp_0 + temp_1));

        vx = (F_IN_E - F_IN_W + F_IN_NE - F_IN_NW + F_IN_SE - F_IN_SW) / rho_0;
        vy = (F_IN_N - F_IN_S + F_IN_NE - F_IN_SE + F_IN_NW - F_IN_SW + 0.5 * Fb) / rho_0;

        rho[k] = nodeRho;
        T[k] = temp;
        u[k] = vx;
        v[k] = vy;
        L[k] = vx * (0.5 * (ny - 1) - y) + vy * (x - 0.5 * (nx - 1));

        square = 1.5 * (vx * vx + vy * vy);
        f_eq0 = 4. / 9. * nodeRho + 4. / 9. * rho_0 * (-square);
        f_eq1 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (3. * vx + 4.5 * vx * vx - square);
        f_eq3 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (-3. * vx + 4.5 * vx * vx - square);
        f_eq2 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (3. * vy + 4.5 * vy * vy - square);
        f_eq4 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (-3. * vy + 4.5 * vy * vy - square);
        product = vx + vy;
        f_eq5 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (3. * product + 4.5 * product * product - square);
        f_eq7 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (-3. * product + 4.5 * product * product - square);
        product = -vx + vy;
        f_eq6 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (3. * product + 4.5 * product * product - square);
        f_eq8 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (-3. * product + 4.5 * product * product - square);

        g_eq0 = 4. / 9. * temp * (1. - square);
        g_eq1 = 1. / 9. * temp * (1. + 3. * vx + 4.5 * vx * vx - square);
        g_eq3 = g_eq1 - 6. * 1. / 9. * vx * temp;
        g_eq2 = 1. / 9. * temp * (1. + 3. * vy + 4.5 * vy * vy - square);
        g_eq4 = g_eq2 - 6. * 1. / 9. * vy * temp;
        product = vx + vy;
        g_eq5 = 1. / 36. * temp * (1. + 3. * product + 4.5 * product * product - square);
        g_eq7 = g_eq5 - 6. * 1. / 36. * product * temp;
        product = -vx + vy;
        g_eq6 = 1. / 36. * temp * (1. + 3. * product + 4.5 * product * product - square);
        g_eq8 = g_eq6 - 6. * 1. / 36. * product * temp;

        tau_inv = 1. / tau;
        F_IN_R += (f_eq0 - F_IN_R) * tau_inv;
        F_IN_E += (f_eq1 - F_IN_E) * tau_inv;
        F_IN_N += (f_eq2 - F_IN_N) * tau_inv;
        F_IN_W += (f_eq3 - F_IN_W) * tau_inv;
        F_IN_S += (f_eq4 - F_IN_S) * tau_inv;
        F_IN_NE += (f_eq5 - F_IN_NE) * tau_inv;
        F_IN_NW += (f_eq6 - F_IN_NW) * tau_inv;
        F_IN_SW += (f_eq7 - F_IN_SW) * tau_inv;
        F_IN_SE += (f_eq8 - F_IN_SE) * tau_inv;

        F_IN_R += (1 - 0.5 * tau_inv) * 4. / 9. * (-3 * vy * Fb);
        F_IN_E += (1 - 0.5 * tau_inv) * 1. / 9. * (-3 * vy * Fb);
        F_IN_N += (1 - 0.5 * tau_inv) * 1. / 9. * (3 * Fb - 3 * vy * Fb + 9 * vy * Fb);
        F_IN_W += (1 - 0.5 * tau_inv) * 1. / 9. * (-3 * vy * Fb);
        F_IN_S += (1 - 0.5 * tau_inv) * 1. / 9. * (-3 * Fb - 3 * vy * Fb + 9 * vy * Fb);
        F_IN_NE += (1 - 0.5 * tau_inv) * 1. / 36. * (3 * Fb - 3 * vy * Fb + 9 * (vx + vy) * Fb);
        F_IN_NW += (1 - 0.5 * tau_inv) * 1. / 36. * (3 * Fb - 3 * vy * Fb + 9 * (-vx + vy) * Fb);
        F_IN_SW += (1 - 0.5 * tau_inv) * 1. / 36. * (-3 * Fb - 3 * vy * Fb - 9 * (-vx - vy) * Fb);
        F_IN_SE += (1 - 0.5 * tau_inv) * 1. / 36. * (-3 * Fb - 3 * vy * Fb - 9 * (vx - vy) * Fb);

        tau_g_inv = 1. / tau_g;
        G_IN_R += (g_eq0 - G_IN_R) * tau_g_inv;
        G_IN_E += (g_eq1 - G_IN_E) * tau_g_inv;
        G_IN_N += (g_eq2 - G_IN_N) * tau_g_inv;
        G_IN_W += (g_eq3 - G_IN_W) * tau_g_inv;
        G_IN_S += (g_eq4 - G_IN_S) * tau_g_inv;
        G_IN_NE += (g_eq5 - G_IN_NE) * tau_g_inv;
        G_IN_NW += (g_eq6 - G_IN_NW) * tau_g_inv;
        G_IN_SW += (g_eq7 - G_IN_SW) * tau_g_inv;
        G_IN_SE += (g_eq8 - G_IN_SE) * tau_g_inv;

        f1_d[k] = F_IN_R;
        f1_d[k + 1 + totalLatticeNum * 1] = F_IN_E;
        f1_d[k + nx + totalLatticeNum * 2] = F_IN_N;
        f1_d[k - 1 + totalLatticeNum * 3] = F_IN_W;
        f1_d[k - nx + totalLatticeNum * 4] = F_IN_S;
        f1_d[k + nx + 1 + totalLatticeNum * 5] = F_IN_NE;
        f1_d[k + nx - 1 + totalLatticeNum * 6] = F_IN_NW;
        f1_d[k - nx - 1 + totalLatticeNum * 7] = F_IN_SW;
        f1_d[k - nx + 1 + totalLatticeNum * 8] = F_IN_SE;

        g1_d[k] = G_IN_R;
        g1_d[k + 1 + totalLatticeNum * 1] = G_IN_E;
        g1_d[k + nx + totalLatticeNum * 2] = G_IN_N;
        g1_d[k - 1 + totalLatticeNum * 3] = G_IN_W;
        g1_d[k - nx + totalLatticeNum * 4] = G_IN_S;
        g1_d[k + nx + 1 + totalLatticeNum * 5] = G_IN_NE;
        g1_d[k + nx - 1 + totalLatticeNum * 6] = G_IN_NW;
        g1_d[k - nx - 1 + totalLatticeNum * 7] = G_IN_SW;
        g1_d[k - nx + 1 + totalLatticeNum * 8] = G_IN_SE;
    }
}

__global__ void BoundaryTreat(int nx, int ny, float tau, float tau_g, float G, int *pointx, int *pointy, int *geoD, float *f0_d, float *f1_d, float *g0_d, float *g1_d, float *rho, float *u, float *v, float *T, float *L)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    if (x >= nx || y >= ny)
        return;
    unsigned int k = x + nx * y;
    unsigned int totalLatticeNum = nx * ny;

    float nodeRho, vx, vy, temp, square, product, tau_inv, tau_g_inv, Fb;
    float f_eq0, f_eq1, f_eq2, f_eq3, f_eq4, f_eq5, f_eq6, f_eq7, f_eq8;
    float g_eq0, g_eq1, g_eq2, g_eq3, g_eq4, g_eq5, g_eq6, g_eq7, g_eq8;
    float f_neq0, f_neq1, f_neq2, f_neq3, f_neq4, f_neq5, f_neq6, f_neq7, f_neq8;
    float g_neq0, g_neq1, g_neq2, g_neq3, g_neq4, g_neq5, g_neq6, g_neq7, g_neq8;
    float F_IN_R, F_IN_E, F_IN_N, F_IN_W, F_IN_S, F_IN_NE, F_IN_NW, F_IN_SW, F_IN_SE;

    float G_IN_R, G_IN_E, G_IN_N, G_IN_W, G_IN_S, G_IN_NE, G_IN_NW, G_IN_SW, G_IN_SE;


    F_IN_R = f0_d[k];
    F_IN_E = f0_d[k + totalLatticeNum * 1];
    F_IN_N = f0_d[k + totalLatticeNum * 2];
    F_IN_W = f0_d[k + totalLatticeNum * 3];
    F_IN_S = f0_d[k + totalLatticeNum * 4];
    F_IN_NE = f0_d[k + totalLatticeNum * 5];
    F_IN_NW = f0_d[k + totalLatticeNum * 6];
    F_IN_SW = f0_d[k + totalLatticeNum * 7];
    F_IN_SE = f0_d[k + totalLatticeNum * 8];

    G_IN_R = g0_d[k];
    G_IN_E = g0_d[k + totalLatticeNum * 1];
    G_IN_N = g0_d[k + totalLatticeNum * 2];
    G_IN_W = g0_d[k + totalLatticeNum * 3];
    G_IN_S = g0_d[k + totalLatticeNum * 4];
    G_IN_NE = g0_d[k + totalLatticeNum * 5];
    G_IN_NW = g0_d[k + totalLatticeNum * 6];
    G_IN_SW = g0_d[k + totalLatticeNum * 7];
    G_IN_SE = g0_d[k + totalLatticeNum * 8];

    nodeRho = rho[k];
    temp = T[k];
    vx = u[k];
    vy = v[k];

    Fb = rho_0 * G * (temp - 0.5 * (temp_0 + temp_1));

    tau_inv = 1. / tau;
    tau_g_inv = 1. / tau_g;

    square = 1.5 * (vx * vx + vy * vy);
    f_eq0 = 4. / 9. * nodeRho + 4. / 9. * rho_0 * (-square);
    f_eq1 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (3. * vx + 4.5 * vx * vx - square);
    f_eq3 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (-3. * vx + 4.5 * vx * vx - square);
    f_eq2 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (3. * vy + 4.5 * vy * vy - square);
    f_eq4 = 1. / 9. * nodeRho + 1. / 9. * rho_0 * (-3. * vy + 4.5 * vy * vy - square);
    product = vx + vy;
    f_eq5 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (3. * product + 4.5 * product * product - square);
    f_eq7 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (-3. * product + 4.5 * product * product - square);
    product = -vx + vy;
    f_eq6 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (3. * product + 4.5 * product * product - square);
    f_eq8 = 1. / 36. * nodeRho + 1. / 36. * rho_0 * (-3. * product + 4.5 * product * product - square);

    g_eq0 = 4. / 9. * temp * (1. - square);
    g_eq1 = 1. / 9. * temp * (1. + 3. * vx + 4.5 * vx * vx - square);
    g_eq3 = g_eq1 - 6. * 1. / 9. * vx * temp;
    g_eq2 = 1. / 9. * temp * (1. + 3. * vy + 4.5 * vy * vy - square);
    g_eq4 = g_eq2 - 6. * 1. / 9. * vy * temp;
    product = vx + vy;
    g_eq5 = 1. / 36. * temp * (1. + 3. * product + 4.5 * product * product - square);
    g_eq7 = g_eq5 - 6. * 1. / 36. * product * temp;
    product = -vx + vy;
    g_eq6 = 1. / 36. * temp * (1. + 3. * product + 4.5 * product * product - square);
    g_eq8 = g_eq6 - 6. * 1. / 36. * product * temp;


    f_neq0 = F_IN_R - f_eq0;
    f_neq1 = F_IN_E - f_eq1;
    f_neq2 = F_IN_N - f_eq2;
    f_neq3 = F_IN_W - f_eq3;
    f_neq4 = F_IN_S - f_eq4;
    f_neq5 = F_IN_NE - f_eq5;
    f_neq6 = F_IN_NW - f_eq6;
    f_neq7 = F_IN_SW - f_eq7;
    f_neq8 = F_IN_SE - f_eq8;

    g_neq0 = G_IN_R - g_eq0;
    g_neq1 = G_IN_E - g_eq1;
    g_neq2 = G_IN_N - g_eq2;
    g_neq3 = G_IN_W - g_eq3;
    g_neq4 = G_IN_S - g_eq4;
    g_neq5 = G_IN_NE - g_eq5;
    g_neq6 = G_IN_NW - g_eq6;
    g_neq7 = G_IN_SW - g_eq7;
    g_neq8 = G_IN_SE - g_eq8;


    if (geoD[k] == 0)
    {


        if (x == 1)
        {
            f_eq1 = 1. / 9. * nodeRho;
            f_eq5 = 1. / 36. * nodeRho;
            f_eq8 = 1. / 36. * nodeRho;
            g_eq1 = 1. / 9. * temp;
            g_eq5 = 1. / 36. * temp;
            g_eq8 = 1. / 36. * temp;


            f1_d[k + totalLatticeNum * 1] = f_eq1 + (1 - tau_inv) * f_neq1;
            g1_d[k + totalLatticeNum * 1] = g_eq1 + (1 - tau_g_inv) * g_neq1;


            f1_d[k + totalLatticeNum * 5] = f_eq5 + (1 - tau_inv) * f_neq5;
            g1_d[k + totalLatticeNum * 5] = g_eq5 + (1 - tau_g_inv) * g_neq5;


            f1_d[k + totalLatticeNum * 8] = f_eq8 + (1 - tau_inv) * f_neq8;
            g1_d[k + totalLatticeNum * 8] = g_eq8 + (1 - tau_g_inv) * g_neq8;
        }


        if (x == nx - 2)
        {
            f_eq3 = 1. / 9. * nodeRho;
            f_eq6 = 1. / 36. * nodeRho;
            f_eq7 = 1. / 36. * nodeRho;
            g_eq3 = 1. / 9. * temp;
            g_eq6 = 1. / 36. * temp;
            g_eq7 = 1. / 36. * temp;


            f1_d[k + totalLatticeNum * 3] = f_eq3 + (1 - tau_inv) * f_neq3;
            g1_d[k + totalLatticeNum * 3] = g_eq3 + (1 - tau_g_inv) * g_neq3;


            f1_d[k + totalLatticeNum * 6] = f_eq6 + (1 - tau_inv) * f_neq6;
            g1_d[k + totalLatticeNum * 6] = g_eq6 + (1 - tau_g_inv) * g_neq6;


            f1_d[k + totalLatticeNum * 7] = f_eq7 + (1 - tau_inv) * f_neq7;
            g1_d[k + totalLatticeNum * 7] = g_eq7 + (1 - tau_g_inv) * g_neq7;
        }


        if (y == 1)
        {
            f_eq2 = 1. / 9. * nodeRho;
            f_eq5 = 1. / 36. * nodeRho;
            f_eq6 = 1. / 36. * nodeRho;
            g_eq2 = 1. / 9. * temp_1;
            g_eq5 = 1. / 36. * temp_1;
            g_eq6 = 1. / 36. * temp_1;


            f1_d[k + totalLatticeNum * 2] = f_eq2 + (1 - tau_inv) * f_neq2;
            g1_d[k + totalLatticeNum * 2] = g_eq2 + (1 - tau_g_inv) * g_neq2;


            f1_d[k + totalLatticeNum * 5] = f_eq5 + (1 - tau_inv) * f_neq5;
            g1_d[k + totalLatticeNum * 5] = g_eq5 + (1 - tau_g_inv) * g_neq5;


            f1_d[k + totalLatticeNum * 6] = f_eq6 + (1 - tau_inv) * f_neq6;
            g1_d[k + totalLatticeNum * 6] = g_eq6 + (1 - tau_g_inv) * g_neq6;
        }


        if (y == ny - 2)
        {
            f_eq4 = 1. / 9. * nodeRho;
            f_eq7 = 1. / 36. * nodeRho;
            f_eq8 = 1. / 36. * nodeRho;
            g_eq4 = 1. / 9. * temp_0;
            g_eq7 = 1. / 36. * temp_0;
            g_eq8 = 1. / 36. * temp_0;


            f1_d[k + totalLatticeNum * 4] = f_eq4 + (1 - tau_inv) * f_neq4;
            g1_d[k + totalLatticeNum * 4] = g_eq4 + (1 - tau_g_inv) * g_neq4;


            f1_d[k + totalLatticeNum * 7] = f_eq7 + (1 - tau_inv) * f_neq7;
            g1_d[k + totalLatticeNum * 7] = g_eq7 + (1 - tau_g_inv) * g_neq7;


            f1_d[k + totalLatticeNum * 8] = f_eq8 + (1 - tau_inv) * f_neq8;
            g1_d[k + totalLatticeNum * 8] = g_eq8 + (1 - tau_g_inv) * g_neq8;
        }
    }

    if (geoD[k] == 1)
    {
        u[k] = v[k] = L[k] = 0.0f;

        if (x == 0)
        {
            T[k] = T[k + 1];
        }
        else if (x == nx - 1)
        {
            T[k] = T[k - 1];
        }

        if (y == 0)
        {
            T[k] = temp_1;
        }
        else if (y == ny - 1)
        {
            T[k] = temp_0;
        }
    }
}

__global__ void calMonitorVariable(int nx, int ny,
                                   const float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ T, const float *__restrict__ L,
                                   float *__restrict__ sumU, float *__restrict__ sumT, float *__restrict__ sumL, float *__restrict__ sumVT, float *__restrict__ sumNu_h, float *__restrict__ sumNu_c,
                                   float *__restrict__ sample_v, int *__restrict__ sample_idx)
{

    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;


    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int localN = blockDim.x * blockDim.y;


    extern __shared__ float sdata[];
    float *sU = sdata;
    float *sT = sdata + localN;
    float *sL = sdata + 2 * localN;
    float *sVT = sdata + 3 * localN;
    float *sNu_h = sdata + 4 * localN;
    float *sNu_c = sdata + 5 * localN;


    float val_U = 0.0;
    float val_T = 0.0;
    float val_L = 0.0;
    float val_VT = 0.0;
    float val_Nu_h = 0.0;
    float val_Nu_c = 0.0;


    if (x < nx && y < ny)
    {
        if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1)
        {
            unsigned int k = x + nx * y;
            float ux = u[k];
            float uy = v[k];
            val_U = ux * ux + uy * uy;
            val_T = T[k];
            val_L = L[k];
            val_VT = uy * T[k];

            if (y == 1)
            {
                val_Nu_h = temp_1 - val_T;
            }
            else if (y == ny - 2)
            {
                val_Nu_c = val_T - temp_0;
            }

            if (k == sample_idx[0])
            {
                sample_v[0] = uy;
            }
            else if (k == sample_idx[1])
            {
                sample_v[1] = uy;
            }
            else if (k == sample_idx[2])
            {
                sample_v[2] = uy;
            }
            else if (k == sample_idx[3])
            {
                sample_v[3] = uy;
            }
        }
    }


    sU[tid] = val_U;
    sT[tid] = val_T;
    sL[tid] = val_L;
    sVT[tid] = val_VT;
    sNu_h[tid] = val_Nu_h;
    sNu_c[tid] = val_Nu_c;
    __syncthreads();


    for (int s = localN / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            sU[tid] += sU[tid + s];
            sT[tid] += sT[tid + s];
            sL[tid] += sL[tid + s];
            sVT[tid] += sVT[tid + s];
            sNu_h[tid] += sNu_h[tid + s];
            sNu_c[tid] += sNu_c[tid + s];
        }
        __syncthreads();
    }


    if (tid == 0)
    {
        atomicAdd(sumU, sU[0]);
        atomicAdd(sumT, sT[0]);
        atomicAdd(sumL, sL[0]);
        atomicAdd(sumVT, sVT[0]);
        atomicAdd(sumNu_h, sNu_h[0]);
        atomicAdd(sumNu_c, sNu_c[0]);
    }
}

struct MPI_LBM_Fluid
{
    float visc, G;
    float tau, tau_g;


    dim3 grid, block;
    unsigned int nx, ny;
    unsigned int blockSizex, blockSizey;
    unsigned int gridSizex, gridSizey;

    int totalLatticeNum;


    int *h_pointx = nullptr, *h_pointy = nullptr, *h_geoD = nullptr;
    float *h_rho = nullptr, *h_u = nullptr, *h_v = nullptr, *h_T = nullptr, *h_L = nullptr;

    int *pointx = nullptr, *pointy = nullptr, *geoD = nullptr;
    float *rho = nullptr, *u = nullptr, *v = nullptr, *T = nullptr, *L = nullptr;
    float *f0_d = nullptr, *f1_d = nullptr, *g0_d = nullptr, *g1_d = nullptr;


    float h_sumU, h_sumT, h_sumL, h_sumVT, h_sumNu_h, h_sumNu_c;
    float *sumU, *sumT, *sumL, *sumVT, *sumNu_h, *sumNu_c;


    int point_ix[4];
    int point_iy[4];
    int h_sample_idx[4];
    int *sample_idx = nullptr;

    float h_sample_v[4];
    float *sample_v = nullptr;

    explicit MPI_LBM_Fluid(
        unsigned int _nx, unsigned int _ny,
        unsigned int _blockx, unsigned int _blocky,
        float _visc, float _G,
        int *argc, char ***argv)
        : nx(_nx), ny(_ny),
          blockSizex(_blockx), blockSizey(_blocky),
          gridSizex((_nx + _blockx - 1) / _blockx), gridSizey((_ny + _blocky - 1) / _blocky),
          visc(_visc), G(_G)
    {
        grid.x = gridSizex;
        grid.y = gridSizey;
        block.x = blockSizex;
        block.y = blockSizey;


        tau = (6. * visc + 1.) / 2.;
        tau_g = (tau - 0.5) / Pr + 0.5;

        totalLatticeNum = nx * ny;


        point_ix[0] = int(0.25 * (nx - 1));
        point_ix[1] = int(0.5 * (nx - 1));
        point_ix[2] = int(0.75 * (nx - 1));
        point_ix[3] = int(0.5 * (nx - 1));

        point_iy[0] = int(0.5 * (ny - 1));
        point_iy[1] = int(0.25 * (ny - 1));
        point_iy[2] = int(0.5 * (ny - 1));
        point_iy[3] = int(0.75 * (ny - 1));

        for (int i = 0; i < 4; i++)
        {
            h_sample_idx[i] = point_ix[i] + nx * point_iy[i];
        }

        allocateMemory();
        init();
    }

    void allocateMemory()
    {
        printf(">>> DIRECTION_NUM = %d, totalLatticeNum = %d\n", DIRECTION_NUM, totalLatticeNum);
        printf(">>> Allocating disf and disg: size = %d\n", totalLatticeNum * DIRECTION_NUM);


        h_pointx = (int *)malloc(sizeof(int) * totalLatticeNum);
        h_pointy = (int *)malloc(sizeof(int) * totalLatticeNum);
        h_geoD = (int *)malloc(sizeof(int) * totalLatticeNum);
        h_rho = (float *)malloc(sizeof(float) * totalLatticeNum);
        h_u = (float *)malloc(sizeof(float) * totalLatticeNum);
        h_v = (float *)malloc(sizeof(float) * totalLatticeNum);
        h_T = (float *)malloc(sizeof(float) * totalLatticeNum);
        h_L = (float *)malloc(sizeof(float) * totalLatticeNum);


        if (!h_rho || !h_u || !h_v || !h_T)
        {
            printf("Host memory allocation failed!\n");
            exit(EXIT_FAILURE);
        }


        hipMalloc((void **)&pointx, sizeof(int) * totalLatticeNum);
        hipMalloc((void **)&pointy, sizeof(int) * totalLatticeNum);
        hipMalloc((void **)&geoD, sizeof(int) * totalLatticeNum);

        hipMalloc((void **)&rho, sizeof(float) * totalLatticeNum);
        hipMalloc((void **)&u, sizeof(float) * totalLatticeNum);
        hipMalloc((void **)&v, sizeof(float) * totalLatticeNum);
        hipMalloc((void **)&T, sizeof(float) * totalLatticeNum);
        hipMalloc((void **)&L, sizeof(float) * totalLatticeNum);

        hipMalloc((void **)&f0_d, sizeof(float) * totalLatticeNum * DIRECTION_NUM);
        hipMalloc((void **)&f1_d, sizeof(float) * totalLatticeNum * DIRECTION_NUM);
        hipMalloc((void **)&g0_d, sizeof(float) * totalLatticeNum * DIRECTION_NUM);
        hipMalloc((void **)&g1_d, sizeof(float) * totalLatticeNum * DIRECTION_NUM);

        hipMalloc((void **)&sumU, sizeof(float));
        hipMalloc((void **)&sumT, sizeof(float));
        hipMalloc((void **)&sumL, sizeof(float));
        hipMalloc((void **)&sumVT, sizeof(float));
        hipMalloc((void **)&sumNu_h, sizeof(float));
        hipMalloc((void **)&sumNu_c, sizeof(float));
        hipMalloc((void **)&sample_v, sizeof(float) * 4);
        hipMalloc((void **)&sample_idx, sizeof(int) * 4);
    }

    void freeMemory()
    {

        if (h_pointx)
        {
            free(h_pointx);
            h_pointx = nullptr;
        }
        if (h_pointy)
        {
            free(h_pointy);
            h_pointy = nullptr;
        }
        if (h_geoD)
        {
            free(h_geoD);
            h_geoD = nullptr;
        }
        if (h_rho)
        {
            free(h_rho);
            h_rho = nullptr;
        }
        if (h_u)
        {
            free(h_u);
            h_u = nullptr;
        }
        if (h_v)
        {
            free(h_v);
            h_v = nullptr;
        }
        if (h_T)
        {
            free(h_T);
            h_T = nullptr;
        }
        if (h_L)
        {
            free(h_L);
            h_L = nullptr;
        }


        if (pointx)
        {
            hipFree(pointx);
            pointx = nullptr;
        }
        if (pointy)
        {
            hipFree(pointy);
            pointy = nullptr;
        }
        if (geoD)
        {
            hipFree(geoD);
            geoD = nullptr;
        }

        if (rho)
        {
            hipFree(rho);
            rho = nullptr;
        }
        if (u)
        {
            hipFree(u);
            u = nullptr;
        }
        if (v)
        {
            hipFree(v);
            v = nullptr;
        }
        if (T)
        {
            hipFree(T);
            T = nullptr;
        }
        if (L)
        {
            hipFree(L);
            L = nullptr;
        }

        if (f0_d)
        {
            hipFree(f0_d);
            f0_d = nullptr;
        }
        if (f1_d)
        {
            hipFree(f1_d);
            f1_d = nullptr;
        }
        if (g0_d)
        {
            hipFree(g0_d);
            g0_d = nullptr;
        }
        if (g1_d)
        {
            hipFree(g1_d);
            g1_d = nullptr;
        }
        if (sumU)
        {
            hipFree(sumU);
            sumU = nullptr;
        }
        if (sumT)
        {
            hipFree(sumT);
            sumT = nullptr;
        }
        if (sumL)
        {
            hipFree(sumL);
            sumL = nullptr;
        }
        if (sumVT)
        {
            hipFree(sumVT);
            sumVT = nullptr;
        }
        if (sumNu_h)
        {
            hipFree(sumNu_h);
            sumNu_h = nullptr;
        }
        if (sumNu_c)
        {
            hipFree(sumNu_c);
            sumNu_c = nullptr;
        }
        if (sample_v)
        {
            hipFree(sample_v);
            sample_v = nullptr;
        }
        if (sample_idx)
        {
            hipFree(sample_idx);
            sample_idx = nullptr;
        }
    }


    int loadInitialField(const char *path)
    {
        FILE *fp = fopen(path, "rb");
        if (!fp) { printf("  [restart] cannot open %s\n", path); return 1; }
        int fx = 0, fy = 0;
        if (fread(&fx, sizeof(int), 1, fp) != 1 || fread(&fy, sizeof(int), 1, fp) != 1) {
            printf("  [restart] bad header\n"); fclose(fp); return 2;
        }
        if (fx != (int)nx || fy != (int)ny) {
            printf("  [restart] grid mismatch: file %dx%d vs case %ux%u\n", fx, fy, nx, ny);
            fclose(fp); return 3;
        }
        size_t n = (size_t)nx * ny;
        float *hu = (float *)malloc(sizeof(float) * n);
        float *hv = (float *)malloc(sizeof(float) * n);
        float *hT = (float *)malloc(sizeof(float) * n);
        if (!hu || !hv || !hT) { printf("  [restart] malloc failed\n"); fclose(fp); return 4; }
        for (size_t i = 0; i < n; i++) {
            float uu, vv, tt; int gg;
            if (fread(&uu, sizeof(float), 1, fp) != 1 ||
                fread(&vv, sizeof(float), 1, fp) != 1 ||
                fread(&tt, sizeof(float), 1, fp) != 1 ||
                fread(&gg, sizeof(int), 1, fp) != 1) {
                printf("  [restart] truncated at %zu / %zu\n", i, n);
                free(hu); free(hv); free(hT); fclose(fp); return 5;
            }
            hu[i] = uu; hv[i] = vv; hT[i] = tt;
        }
        fclose(fp);

        float *du = nullptr, *dv = nullptr, *dT = nullptr;
        hipMalloc((void **)&du, sizeof(float) * n);
        hipMalloc((void **)&dv, sizeof(float) * n);
        hipMalloc((void **)&dT, sizeof(float) * n);
        hipMemcpy(du, hu, sizeof(float) * n, hipMemcpyHostToDevice);
        hipMemcpy(dv, hv, sizeof(float) * n, hipMemcpyHostToDevice);
        hipMemcpy(dT, hT, sizeof(float) * n, hipMemcpyHostToDevice);

        init_from_field<<<grid, block>>>(nx, ny, du, dv, dT, pointx, pointy,
                                         f0_d, f1_d, g0_d, g1_d);
        hipDeviceSynchronize();

        hipFree(du); hipFree(dv); hipFree(dT);
        free(hu); free(hv); free(hT);
        printf("  [restart] loaded %s (%dx%d)\n", path, fx, fy);
        return 0;
    }

    void init()
    {
        int loaded = 0;
        if (init_file[0] != '\0')
        {
            if (loadInitialField(init_file) != 0) exit(EXIT_FAILURE);
            loaded = 1;
        }
        if (!loaded)
            initf<<<grid, block>>>(nx, ny, pointx, pointy, f0_d, f1_d, g0_d, g1_d);
        LBMeshing<<<grid, block>>>(nx, ny, pointx, pointy, geoD);
        hipMemcpy(sample_idx, h_sample_idx, 4 * sizeof(int), hipMemcpyHostToDevice);
        printf("complete initialize \n");
    }

    void singleGPUcycleStep(int step, int tbegin, int tend)
    {
        if (step % 2 == 1)
        {
            LBCollisionStreaming<<<grid, block>>>(nx, ny, tau, tau_g, G, pointx, pointy, geoD, f0_d, f1_d, g0_d, g1_d, rho, u, v, T, L);
            BoundaryTreat<<<grid, block>>>(nx, ny, tau, tau_g, G, pointx, pointy, geoD, f0_d, f1_d, g0_d, g1_d, rho, u, v, T, L);
        }
        else
        {
            LBCollisionStreaming<<<grid, block>>>(nx, ny, tau, tau_g, G, pointx, pointy, geoD, f1_d, f0_d, g1_d, g0_d, rho, u, v, T, L);
            BoundaryTreat<<<grid, block>>>(nx, ny, tau, tau_g, G, pointx, pointy, geoD, f1_d, f0_d, g1_d, g0_d, rho, u, v, T, L);
        }
    }

    void cpyMinitorVarToHost()
    {

        hipMemcpy(&h_sumU, sumU, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(&h_sumT, sumT, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(&h_sumL, sumL, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(&h_sumVT, sumVT, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(&h_sumNu_h, sumNu_h, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(&h_sumNu_c, sumNu_c, sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(h_sample_v, sample_v, sizeof(float) * 4, hipMemcpyDeviceToHost);
    }

    void cpyDeviceToHost()
    {
        hipMemcpy(h_geoD, geoD, sizeof(int) * totalLatticeNum, hipMemcpyDeviceToHost);
        hipMemcpy(h_u, u, sizeof(float) * totalLatticeNum, hipMemcpyDeviceToHost);
        hipMemcpy(h_v, v, sizeof(float) * totalLatticeNum, hipMemcpyDeviceToHost);
        hipMemcpy(h_T, T, sizeof(float) * totalLatticeNum, hipMemcpyDeviceToHost);

    }

    void calMonitorVar()
    {
        int localN = blockSizex * blockSizey;
        size_t shmemSize = 6 * localN * sizeof(float);

        hipMemset(sumU, 0, sizeof(float));
        hipMemset(sumT, 0, sizeof(float));
        hipMemset(sumL, 0, sizeof(float));
        hipMemset(sumVT, 0, sizeof(float));
        hipMemset(sumNu_h, 0, sizeof(float));
        hipMemset(sumNu_c, 0, sizeof(float));

        calMonitorVariable<<<grid, block, shmemSize>>>(
            nx, ny, u, v, T, L,
            sumU, sumT, sumL, sumVT, sumNu_h, sumNu_c,
            sample_v, sample_idx);
    }

    ~MPI_LBM_Fluid()
    {
        freeMemory();
    }
};

int main(int argc, char **argv)
{
    int step;
    float Ra, Ma;

    int nx, ny;
    int tbegin, tend, t_warm_up, monitor_interval;
    double postproc_intervall;
    int downsample;

    readFluidParameter(Ra, Ma, nx, ny, tbegin, tend, postproc_intervall, t_warm_up, downsample);
    ini_monitor_file();
    printf("Ra = %E, Ma = %f\n nx = %d, ny = %d\n downsample = %dx%d\n tbegin = %d, tend = %d\n postproc_interval = %.6f, t_warm_up = %d\n", Ra, Ma, nx, ny, downsample, downsample, tbegin, tend, postproc_intervall, t_warm_up);

    int free_fall_time = (ny - 1) / (Ma * 1 / sqrt(3));

    tend = tend * free_fall_time;

    postproc_intervall = postproc_intervall * free_fall_time;

    monitor_interval = (int)(free_fall_time * 0.01);

    float visc = Ma * (ny - 1) * sqrt(Pr / (Ra * 3));
    float alpha = visc / Pr;
    float G = Ma * Ma / (3 * (ny - 1));

    int fluidNum = (nx - 2) * (ny - 2);

    printf("visc is %.4E,  g*beta is %.4E\n", visc, G);

    MPI_LBM_Fluid fluid(nx, ny, 128, 1, visc, G, &argc, &argv);

    printf("Waiting......,the main integrate loop will begin \n");
    printf("tbegin is %d, tend is %d, sampling interval is %.6f \n", tbegin, tend, postproc_intervall);

    int warm_steps = t_warm_up * free_fall_time;
    long save_start = (long)tbegin + warm_steps;
    if (save_start > tend) save_start = tend;
    int n_target = (int)(((tend - save_start) / (double)free_fall_time)
                         / (postproc_intervall / (double)free_fall_time) + 0.5);


    int save_interval_steps;
    if (n_target > 1)
        save_interval_steps = (int)((double)(tend - save_start) / (n_target - 1) + 0.5);
    else
        save_interval_steps = tend - save_start + 1;
    if (save_interval_steps < 1) save_interval_steps = 1;


    long next_save = save_start;
    int save_counter = 0;

    printf("[Sampling] n_target=%d, interval=%d steps, warmup=%d tf, first_step=%ld\n",
           n_target, save_interval_steps, t_warm_up, next_save);

    for (step = tbegin; step <= tend; step++)
    {
        fluid.singleGPUcycleStep(step, tbegin, tend);

        if (step % monitor_interval == 0)
        {
            fluid.calMonitorVar();
            fluid.cpyMinitorVarToHost();
            write_monitor_data(step, monitor_interval, nx, ny, fluid.h_sumU, fluid.h_sumT, fluid.h_sumL, fluid.h_sumVT, fluid.h_sumNu_h, fluid.h_sumNu_c, fluid.h_sample_v, fluidNum, alpha);
        }


        if (step >= next_save && save_counter < n_target)
        {

            if (keep_last_files > 0 && save_counter >= keep_last_files) {
                char oldpath[200];
                snprintf(oldpath, sizeof(oldpath), "%s%dT.bin", FlowPath,
                         save_counter - keep_last_files);
                remove(oldpath);
            }
            fluid.cpyDeviceToHost();
            write_data_binary_downsampled(save_counter, nx, ny,
                                           fluid.h_u, fluid.h_v, fluid.h_T, fluid.h_geoD,
                                           downsample);
            save_counter++;
            next_save += save_interval_steps;
        }
    }

    printf("[Sampling DONE] total_files_saved=%d (target=%d)\n", save_counter, n_target);
}
