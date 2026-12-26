typedef struct {
        unsigned int rows;
        unsigned int cols;
        double **mat_data;
} matrix_struct;

matrix_struct *get_matrix_struct(char matrix[]);
void multiply_matrix_row(const matrix_struct *m_1, const matrix_struct *m_2,
                         matrix_struct *result_matrix, int row);
void print_matrix(matrix_struct *matrix_to_print);
void free_matrix(matrix_struct *matrix_to_free);

