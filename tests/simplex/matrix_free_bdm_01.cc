// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------


// FEEvaluation with FE_SimplexBDM on affine and curved (MappingFE of degree 2)
// simplex meshes with faces in all orientations: the matrix-free operator
// with mass, gradient and divergence terms equals the matrix assembled with
// FEValues.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include "../tests.h"


template <int dim>
void
test(const unsigned int degree, const unsigned int mapping_degree)
{
  Triangulation<dim> hex, tria;
  GridGenerator::hyper_ball(hex);
  GridGenerator::convert_hypercube_to_simplex_mesh(hex, tria);
  tria.set_manifold(0, SphericalManifold<dim>());
  tria.refine_global(1);

  const FE_SimplexBDM<dim> fe(degree);
  const MappingFE<dim>     mapping{FE_SimplexP<dim>(mapping_degree)};
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const QGaussSimplex<dim> quadrature(std::min(degree + 2, 4u));

  AffineConstraints<double> constraints;
  constraints.close();

  using VectorizedArrayType = VectorizedArray<double>;
  typename MatrixFree<dim, double, VectorizedArrayType>::AdditionalData data;
  data.mapping_update_flags = update_values | update_gradients;
  MatrixFree<dim, double, VectorizedArrayType> matrix_free;
  matrix_free.reinit(mapping, dof_handler, constraints, quadrature, data);

  // assemble mass + grad:grad + div div with FEValues
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity;
  sparsity.copy_from(dsp);
  SparseMatrix<double> matrix(sparsity);

  const FEValuesExtractors::Vector velocity(0);
  FEValues<dim> fe_values(mapping,
                          fe,
                          quadrature,
                          update_values | update_gradients | update_JxW_values);
  FullMatrix<double> cell_matrix(fe.n_dofs_per_cell(), fe.n_dofs_per_cell());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell_matrix = 0;
      for (const unsigned int q : fe_values.quadrature_point_indices())
        for (const unsigned int i : fe_values.dof_indices())
          for (const unsigned int j : fe_values.dof_indices())
            cell_matrix(i, j) +=
              (fe_values[velocity].value(i, q) *
                 fe_values[velocity].value(j, q) +
               scalar_product(fe_values[velocity].gradient(i, q),
                              fe_values[velocity].gradient(j, q)) +
               fe_values[velocity].divergence(i, q) *
                 fe_values[velocity].divergence(j, q)) *
              fe_values.JxW(q);
      cell->get_dof_indices(dof_indices);
      constraints.distribute_local_to_global(cell_matrix, dof_indices, matrix);
    }

  LinearAlgebra::distributed::Vector<double> src, dst, reference;
  matrix_free.initialize_dof_vector(src);
  matrix_free.initialize_dof_vector(dst);
  matrix_free.initialize_dof_vector(reference);
  for (unsigned int i = 0; i < src.size(); ++i)
    src(i) = random_value<double>(-1., 1.);
  matrix.vmult(reference, src);

  matrix_free.template cell_loop<LinearAlgebra::distributed::Vector<double>,
                                 LinearAlgebra::distributed::Vector<double>>(
    [](const MatrixFree<dim, double, VectorizedArrayType> &matrix_free,
       LinearAlgebra::distributed::Vector<double>         &dst,
       const LinearAlgebra::distributed::Vector<double>   &src,
       const std::pair<unsigned int, unsigned int>        &range) {
      FEEvaluation<dim, -1, 0, dim, double, VectorizedArrayType> phi(
        matrix_free);
      for (unsigned int cell = range.first; cell < range.second; ++cell)
        {
          phi.reinit(cell);
          phi.gather_evaluate(src,
                              EvaluationFlags::values |
                                EvaluationFlags::gradients);
          for (const unsigned int q : phi.quadrature_point_indices())
            {
              const auto divergence = phi.get_divergence(q);
              auto       gradient   = phi.get_gradient(q);
              for (unsigned int d = 0; d < dim; ++d)
                gradient[d][d] += divergence;
              phi.submit_value(phi.get_value(q), q);
              phi.submit_gradient(gradient, q);
            }
          phi.integrate_scatter(EvaluationFlags::values |
                                  EvaluationFlags::gradients,
                                dst);
        }
    },
    dst,
    src,
    true);

  dst -= reference;
  deallog << fe.get_name() << " mapping degree " << mapping_degree
          << " relative error: "
          << (dst.linfty_norm() < 1e-10 * reference.linfty_norm() ? "ok" :
                                                                    "FAILED")
          << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    for (unsigned int mapping_degree = 1; mapping_degree <= 2; ++mapping_degree)
      {
        test<2>(degree, mapping_degree);
        test<3>(degree, mapping_degree);
      }
}
