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


// MatrixFreeTools::compute_matrix() for H(div) conforming elements on meshes
// where the shape functions of neighboring cells carry different signs: the
// assembled matrix of an operator with cell and face terms gives the same
// result as the matrix-free operator. Checked for FE_RaviartThomasNodal on a
// 2d ball and on a 3d mesh with non-standard face orientations, and for
// FE_SimplexBDM on 2d and 3d balls split into simplices.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/tools.h>

#include "../tests.h"


using VectorType = LinearAlgebra::distributed::Vector<double>;

template <int dim>
using FECellEval = FEEvaluation<dim, -1, 0, dim, double>;
template <int dim>
using FEFaceEval = FEFaceEvaluation<dim, -1, 0, dim, double>;



template <int dim>
void
cell_operation(FECellEval<dim> &phi)
{
  phi.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);
  for (const unsigned int q : phi.quadrature_point_indices())
    {
      phi.submit_value(phi.get_value(q), q);
      Tensor<2, dim, VectorizedArray<double>> gradient = phi.get_gradient(q);
      const auto divergence                            = phi.get_divergence(q);
      for (unsigned int d = 0; d < dim; ++d)
        gradient[d][d] += divergence;
      phi.submit_gradient(gradient, q);
    }
  phi.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
}



template <int dim>
void
face_operation(FEFaceEval<dim> &phi_m, FEFaceEval<dim> &phi_p)
{
  phi_m.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);
  phi_p.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);
  for (const unsigned int q : phi_m.quadrature_point_indices())
    {
      const auto n    = phi_m.normal_vector(q);
      const auto jump = phi_m.get_value(q) - phi_p.get_value(q);
      const auto average_normal_gradient =
        0.5 * (phi_m.get_gradient(q) + phi_p.get_gradient(q)) * n;
      const auto test_value = 10. * jump - average_normal_gradient;
      Tensor<2, dim, VectorizedArray<double>> test_gradient;
      for (unsigned int c = 0; c < dim; ++c)
        for (unsigned int d = 0; d < dim; ++d)
          test_gradient[c][d] = -0.5 * jump[c] * n[d];
      phi_m.submit_value(test_value, q);
      phi_p.submit_value(-test_value, q);
      phi_m.submit_gradient(test_gradient, q);
      phi_p.submit_gradient(test_gradient, q);
    }
  phi_m.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
  phi_p.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
}



template <int dim>
void
boundary_operation(FEFaceEval<dim> &phi)
{
  phi.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);
  for (const unsigned int q : phi.quadrature_point_indices())
    {
      const auto                              n     = phi.normal_vector(q);
      const auto                              value = phi.get_value(q);
      Tensor<2, dim, VectorizedArray<double>> test_gradient;
      for (unsigned int c = 0; c < dim; ++c)
        for (unsigned int d = 0; d < dim; ++d)
          test_gradient[c][d] = -value[c] * n[d];
      phi.submit_value(10. * value - phi.get_gradient(q) * n, q);
      phi.submit_gradient(test_gradient, q);
    }
  phi.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
}



template <int dim>
void
test(const Triangulation<dim> &tria,
     const FiniteElement<dim> &fe,
     const Mapping<dim>       &mapping,
     const Quadrature<dim>    &quadrature,
     const std::string        &label)
{
  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  AffineConstraints<double> constraints;
  constraints.close();

  typename MatrixFree<dim, double>::AdditionalData data;
  data.mapping_update_flags = update_values | update_gradients;
  data.mapping_update_flags_inner_faces =
    update_values | update_gradients | update_normal_vectors;
  data.mapping_update_flags_boundary_faces =
    update_values | update_gradients | update_normal_vectors;
  MatrixFree<dim, double> matrix_free;
  if (fe.reference_cell().is_hyper_cube())
    matrix_free.reinit(mapping, dof_handler, constraints, quadrature, data);
  else
    matrix_free.reinit(mapping,
                       dof_handler,
                       constraints,
                       hp::QCollection<dim>(quadrature),
                       data);

  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity;
  sparsity.copy_from(dsp);
  SparseMatrix<double> matrix(sparsity);
  MatrixFreeTools::compute_matrix<dim, -1, 0, dim, double>(
    matrix_free,
    constraints,
    matrix,
    &cell_operation<dim>,
    &face_operation<dim>,
    &boundary_operation<dim>);

  VectorType src, dst, reference;
  matrix_free.initialize_dof_vector(src);
  matrix_free.initialize_dof_vector(dst);
  matrix_free.initialize_dof_vector(reference);
  for (unsigned int i = 0; i < src.size(); ++i)
    src(i) = random_value<double>(-1., 1.);
  matrix.vmult(reference, src);

  matrix_free.template loop<VectorType, VectorType>(
    [](const MatrixFree<dim, double>               &matrix_free,
       VectorType                                  &dst,
       const VectorType                            &src,
       const std::pair<unsigned int, unsigned int> &range) {
      FECellEval<dim> phi(matrix_free);
      for (unsigned int cell = range.first; cell < range.second; ++cell)
        {
          phi.reinit(cell);
          phi.read_dof_values(src);
          cell_operation(phi);
          phi.distribute_local_to_global(dst);
        }
    },
    [](const MatrixFree<dim, double>               &matrix_free,
       VectorType                                  &dst,
       const VectorType                            &src,
       const std::pair<unsigned int, unsigned int> &range) {
      FEFaceEval<dim> phi_m(matrix_free, true), phi_p(matrix_free, false);
      for (unsigned int face = range.first; face < range.second; ++face)
        {
          phi_m.reinit(face);
          phi_p.reinit(face);
          phi_m.read_dof_values(src);
          phi_p.read_dof_values(src);
          face_operation(phi_m, phi_p);
          phi_m.distribute_local_to_global(dst);
          phi_p.distribute_local_to_global(dst);
        }
    },
    [](const MatrixFree<dim, double>               &matrix_free,
       VectorType                                  &dst,
       const VectorType                            &src,
       const std::pair<unsigned int, unsigned int> &range) {
      FEFaceEval<dim> phi(matrix_free, true);
      for (unsigned int face = range.first; face < range.second; ++face)
        {
          phi.reinit(face);
          phi.read_dof_values(src);
          boundary_operation(phi);
          phi.distribute_local_to_global(dst);
        }
    },
    dst,
    src,
    true);

  dst -= reference;
  deallog << label << " " << fe.get_name() << ": "
          << (dst.linfty_norm() < 1e-10 * reference.linfty_norm() ? "ok" :
                                                                    "FAILED")
          << std::endl;
}



int
main()
{
  initlog();

  // FE_RaviartThomasNodal
  {
    Triangulation<2> tria;
    GridGenerator::hyper_ball(tria);
    tria.refine_global(1);
    for (unsigned int degree = 0; degree < 3; ++degree)
      test<2>(tria,
              FE_RaviartThomasNodal<2>(degree),
              MappingQ<2>(2),
              QGauss<2>(degree + 2),
              "hyper_ball");
  }
  for (unsigned int variant = 0; variant < 2; ++variant)
    {
      Triangulation<3> tria;
      GridGenerator::non_standard_orientation_mesh(
        tria, variant == 0, variant == 1, true, true);
      for (unsigned int degree = 0; degree < 2; ++degree)
        test<3>(tria,
                FE_RaviartThomasNodal<3>(degree),
                MappingQ<3>(1),
                QGauss<3>(degree + 2),
                "non_standard_orientation_mesh");
    }

  // FE_SimplexBDM
  {
    Triangulation<2> tria_hex, tria;
    GridGenerator::hyper_ball(tria_hex);
    GridGenerator::convert_hypercube_to_simplex_mesh(tria_hex, tria);
    for (unsigned int degree = 1; degree < 4; ++degree)
      test<2>(tria,
              FE_SimplexBDM<2>(degree),
              MappingFE<2>(FE_SimplexP<2>(1)),
              QGaussSimplex<2>(std::min(degree + 2, 4u)),
              "simplex ball");
  }
  {
    Triangulation<3> tria_hex, tria;
    GridGenerator::hyper_ball(tria_hex);
    GridGenerator::convert_hypercube_to_simplex_mesh(tria_hex, tria);
    for (unsigned int degree = 1; degree < 3; ++degree)
      test<3>(tria,
              FE_SimplexBDM<3>(degree),
              MappingFE<3>(FE_SimplexP<3>(1)),
              QGaussSimplex<3>(std::min(degree + 2, 4u)),
              "simplex ball");
  }
}
