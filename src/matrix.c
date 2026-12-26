#include <stdio.h>
#include <stdlib.h>
#include <malloc.h>
#include <string.h>
#include "matrix.h"

#if defined(__AVX__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

matrix_struct *get_matrix_struct(char matrix[]) {
    matrix_struct *m = malloc(sizeof(matrix_struct));
    m->rows = 0;
    m->cols = 0;
    FILE* myfile = fopen(matrix, "r");
    
    if(myfile == NULL) {
        printf("Error: The file you entered could not be found.\n");
        exit(EXIT_FAILURE);
    }
    // get the rows and columns
    int ch = 0;
    do {
        ch = fgetc(myfile);
        
        // count the columns at the first line (looking for "\t")
        if(m->rows == 0 && ch == '\t')
            m->cols++;
        
        // count the rows with "\n"
        if(ch == '\n')
            m->rows++;
            
    } while (ch != EOF);
    
    // write rows and cols to struct
    m->cols++;
    
    // allocate memory for matrix data
    m->mat_data = calloc(m->rows, sizeof(double*)); 
    int i;
    for(i=0; i < m->rows; ++i)
        m->mat_data[i]=calloc(m->cols, sizeof(double));
        
    
    rewind(myfile);
    int x,y;
    
    // fill matrix with data
    for(x = 0; x < m->rows; x++) {
        for(y = 0; y < m->cols; y++) {
            if (!fscanf(myfile, "%lf", &m->mat_data[x][y])) 
            break;
        }
    }
    
    fclose(myfile);

    return m;
}

void multiply_matrix_row(const matrix_struct *m_1, const matrix_struct *m_2,
                         matrix_struct *result_matrix, int row) {
    const int cols = (int)result_matrix->cols;
    const int inner = (int)m_1->cols;
    const int jb = 256;
    double *restrict c_row = result_matrix->mat_data[row];
    const double *restrict a_row = m_1->mat_data[row];
    double *const *b_rows = m_2->mat_data;

    for (int jj = 0; jj < cols; jj += jb) {
        const int j_end = (jj + jb < cols) ? (jj + jb) : cols;
        int k = 0;
        for (; k + 4 <= inner; k += 4) {
            const double a0 = a_row[k];
            const double a1 = a_row[k + 1];
            const double a2 = a_row[k + 2];
            const double a3 = a_row[k + 3];
            const double *restrict b0 = b_rows[k];
            const double *restrict b1 = b_rows[k + 1];
            const double *restrict b2 = b_rows[k + 2];
            const double *restrict b3 = b_rows[k + 3];
            int j = jj;
#if defined(__AVX__)
            const __m256d va0 = _mm256_set1_pd(a0);
            const __m256d va1 = _mm256_set1_pd(a1);
            const __m256d va2 = _mm256_set1_pd(a2);
            const __m256d va3 = _mm256_set1_pd(a3);
            for (; j + 4 <= j_end; j += 4) {
                __m256d vc = _mm256_loadu_pd(c_row + j);
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va0, _mm256_loadu_pd(b0 + j)));
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va1, _mm256_loadu_pd(b1 + j)));
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va2, _mm256_loadu_pd(b2 + j)));
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va3, _mm256_loadu_pd(b3 + j)));
                _mm256_storeu_pd(c_row + j, vc);
            }
#elif defined(__SSE2__)
            const __m128d va0 = _mm_set1_pd(a0);
            const __m128d va1 = _mm_set1_pd(a1);
            const __m128d va2 = _mm_set1_pd(a2);
            const __m128d va3 = _mm_set1_pd(a3);
            for (; j + 2 <= j_end; j += 2) {
                __m128d vc = _mm_loadu_pd(c_row + j);
                vc = _mm_add_pd(vc, _mm_mul_pd(va0, _mm_loadu_pd(b0 + j)));
                vc = _mm_add_pd(vc, _mm_mul_pd(va1, _mm_loadu_pd(b1 + j)));
                vc = _mm_add_pd(vc, _mm_mul_pd(va2, _mm_loadu_pd(b2 + j)));
                vc = _mm_add_pd(vc, _mm_mul_pd(va3, _mm_loadu_pd(b3 + j)));
                _mm_storeu_pd(c_row + j, vc);
            }
#endif
            for (; j < j_end; j++) {
                double c = c_row[j];
                c += a0 * b0[j];
                c += a1 * b1[j];
                c += a2 * b2[j];
                c += a3 * b3[j];
                c_row[j] = c;
            }
        }
        for (; k < inner; k++) {
            const double aik = a_row[k];
            const double *restrict b_row = b_rows[k];
            int j = jj;
#if defined(__AVX__)
            const __m256d va = _mm256_set1_pd(aik);
            for (; j + 4 <= j_end; j += 4) {
                __m256d vc = _mm256_loadu_pd(c_row + j);
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j)));
                _mm256_storeu_pd(c_row + j, vc);
            }
#elif defined(__SSE2__)
            const __m128d va = _mm_set1_pd(aik);
            for (; j + 2 <= j_end; j += 2) {
                __m128d vc = _mm_loadu_pd(c_row + j);
                vc = _mm_add_pd(vc, _mm_mul_pd(va, _mm_loadu_pd(b_row + j)));
                _mm_storeu_pd(c_row + j, vc);
            }
#endif
            for (; j < j_end; j++) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

void print_matrix(matrix_struct *matrix_to_print){
    int i,j;
    for(i = 0; i < matrix_to_print->rows; i++) {
        for(j = 0; j < matrix_to_print->cols; j++) {
            printf("%lf\t",matrix_to_print->mat_data[i][j]); //Use lf format specifier, \n is for new line
        }
        printf("\n");
    }
}

void free_matrix(matrix_struct *matrix_to_free) {
    for(int i = 0; i < matrix_to_free->rows; i++) {
        free(matrix_to_free->mat_data[i]);
    }
    free(matrix_to_free->mat_data);
    free(matrix_to_free);
}

