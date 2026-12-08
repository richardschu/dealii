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


// FEFaceEvaluation with FE_SimplexBDM on affine and curved (MappingFE of
// degree 2) simplex meshes with faces in all orientations: the matrix-free
// face operator of an interior penalty method for the vector Laplacian equals
// the matrix assembled with FEInterfaceValues and FEFaceValues.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_interface_values.h>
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
  if (dim == 2)
    tria.refine_global(1);

  const FE_SimplexBDM<dim> fe(degree);
  const MappingFE<dim>     mapping{FE_SimplexP<dim>(mapping_degree)};
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const QGaussSimplex<dim>     quadrature(std::min(degree + 2, 4u));
  const QGaussSimplex<dim - 1> face_quadrature(std::min(degree + 2, 4u));

  AffineConstraints<double> constraints;
  constraints.close();

  using VectorizedArrayType = VectorizedArray<double>;
  typename MatrixFree<dim, double, VectorizedArrayType>::AdditionalData data;
  data.mapping_update_flags = update_values | update_gradients;
  data.mapping_update_flags_inner_faces =
    update_values | update_gradients | update_normal_vectors;
  data.mapping_update_flags_boundary_faces =
    update_values | update_gradients | update_normal_vectors;
  MatrixFree<dim, double, VectorizedArrayType> matrix_free;
  matrix_free.reinit(
    mapping, dof_handler, constraints, hp::QCollection<dim>(quadrature), data);

  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity;
  sparsity.copy_from(dsp);
  SparseMatrix<double> matrix(sparsity);

  // face terms: [u].[v] - ({grad u} n).[v] - [u].({grad v} n) on interior
  // faces and the same with one-sided values on the boundary
  const FEValuesExtractors::Vector velocity(0);
  FEInterfaceValues<dim> fe_interface_values(mapping,
                                             fe,
                                             face_quadrature,
                                             update_values | update_gradients |
                                               update_JxW_values |
                                               update_normal_vectors);
  FEFaceValues<dim> fe_face_values(mapping,
                                   fe,
                                   face_quadrature,
                                   update_values | update_gradients |
                                     update_JxW_values | update_normal_vectors);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (cell->at_boundary(f))
        {
          fe_face_values.reinit(cell, f);
          FullMatrix<double> face_matrix(fe.n_dofs_per_cell(),
                                         fe.n_dofs_per_cell());
          for (const unsigned int q : fe_face_values.quadrature_point_indices())
            {
              const Tensor<1, dim> n = fe_face_values.normal_vector(q);
              for (const unsigned int i : fe_face_values.dof_indices())
                for (const unsigned int j : fe_face_values.dof_indices())
                  face_matrix(i, j) +=
                    (fe_face_values[velocity].value(i, q) *
                       fe_face_values[velocity].value(j, q) -
                     (fe_face_values[velocity].gradient(j, q) * n) *
                       fe_face_values[velocity].value(i, q) -
                     (fe_face_values[velocity].gradient(i, q) * n) *
                       fe_face_values[velocity].value(j, q)) *
                    fe_face_values.JxW(q);
            }
          cell->get_dof_indices(dof_indices);
          constraints.distribute_local_to_global(face_matrix,
                                                 dof_indices,
                                                 matrix);
        }
      else if (cell->neighbor(f)->index() > cell->index())
        {
          fe_interface_values.reinit(cell,
                                     f,
                                     numbers::invalid_unsigned_int,
                                     cell->neighbor(f),
                                     cell->neighbor_of_neighbor(f),
                                     numbers::invalid_unsigned_int);
          const unsigned int n_dofs =
            fe_interface_values.n_current_interface_dofs();
          FullMatrix<double> face_matrix(n_dofs, n_dofs);
          for (const unsigned int q :
               fe_interface_values.quadrature_point_indices())
            {
              const Tensor<1, dim> n = fe_interface_values.normal_vector(q);
              for (unsigned int i = 0; i < n_dofs; ++i)
                for (unsigned int j = 0; j < n_dofs; ++j)
                  face_matrix(i, j) +=
                    (fe_interface_values[velocity].jump_in_values(i, q) *
                       fe_interface_values[velocity].jump_in_values(j, q) -
                     (fe_interface_values[velocity].average_of_gradients(j, q) *
                      n) *
                       fe_interface_values[velocity].jump_in_values(i, q) -
                     (fe_interface_values[velocity].average_of_gradients(i, q) *
                      n) *
                       fe_interface_values[velocity].jump_in_values(j, q)) *
                    fe_interface_values.JxW(q);
            }
          constraints.distribute_local_to_global(
            face_matrix,
            fe_interface_values.get_interface_dof_indices(),
            matrix);
        }

  LinearAlgebra::distributed::Vector<double> src, dst, reference;
  matrix_free.initialize_dof_vector(src);
  matrix_free.initialize_dof_vector(dst);
  matrix_free.initialize_dof_vector(reference);
  for (unsigned int i = 0; i < src.size(); ++i)
    src(i) = random_value<double>(-1., 1.);
  matrix.vmult(reference, src);

  using VectorType = LinearAlgebra::distributed::Vector<double>;
  using FaceEval =
    FEFaceEvaluation<dim, -1, 0, dim, double, VectorizedArrayType>;
  matrix_free.template loop<VectorType, VectorType>(
    [](const MatrixFree<dim, double, VectorizedArrayType> &,
       VectorType &,
       const VectorType &,
       const std::pair<unsigned int, unsigned int> &) {},
    [](const MatrixFree<dim, double, VectorizedArrayType> &matrix_free,
       VectorType                                         &dst,
       const VectorType                                   &src,
       const std::pair<unsigned int, unsigned int>        &range) {
      FaceEval phi_m(matrix_free, true), phi_p(matrix_free, false);
      for (unsigned int face = range.first; face < range.second; ++face)
        {
          phi_m.reinit(face);
          phi_p.reinit(face);
          phi_m.gather_evaluate(src,
                                EvaluationFlags::values |
                                  EvaluationFlags::gradients);
          phi_p.gather_evaluate(src,
                                EvaluationFlags::values |
                                  EvaluationFlags::gradients);
          for (const unsigned int q : phi_m.quadrature_point_indices())
            {
              const auto n    = phi_m.normal_vector(q);
              const auto jump = phi_m.get_value(q) - phi_p.get_value(q);
              const auto average_normal_gradient =
                0.5 * (phi_m.get_gradient(q) + phi_p.get_gradient(q)) * n;
              const auto test_value = jump - average_normal_gradient;
              Tensor<2, dim, VectorizedArrayType> test_gradient;
              for (unsigned int c = 0; c < dim; ++c)
                for (unsigned int d = 0; d < dim; ++d)
                  test_gradient[c][d] = -0.5 * jump[c] * n[d];
              phi_m.submit_value(test_value, q);
              phi_p.submit_value(-test_value, q);
              phi_m.submit_gradient(test_gradient, q);
              phi_p.submit_gradient(test_gradient, q);
            }
          phi_m.integrate_scatter(EvaluationFlags::values |
                                    EvaluationFlags::gradients,
                                  dst);
          phi_p.integrate_scatter(EvaluationFlags::values |
                                    EvaluationFlags::gradients,
                                  dst);
        }
    },
    [](const MatrixFree<dim, double, VectorizedArrayType> &matrix_free,
       VectorType                                         &dst,
       const VectorType                                   &src,
       const std::pair<unsigned int, unsigned int>        &range) {
      FaceEval phi(matrix_free, true);
      for (unsigned int face = range.first; face < range.second; ++face)
        {
          phi.reinit(face);
          phi.gather_evaluate(src,
                              EvaluationFlags::values |
                                EvaluationFlags::gradients);
          for (const unsigned int q : phi.quadrature_point_indices())
            {
              const auto                          n     = phi.normal_vector(q);
              const auto                          value = phi.get_value(q);
              Tensor<2, dim, VectorizedArrayType> test_gradient;
              for (unsigned int c = 0; c < dim; ++c)
                for (unsigned int d = 0; d < dim; ++d)
                  test_gradient[c][d] = -value[c] * n[d];
              phi.submit_value(value - phi.get_gradient(q) * n, q);
              phi.submit_gradient(test_gradient, q);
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
