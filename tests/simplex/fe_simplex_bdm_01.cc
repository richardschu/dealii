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


// FE_SimplexBDM: continuity of the normal component of a random finite element
// function across faces seen in all orientations, and exact L2 projection of
// a vector-valued polynomial of degree k, on meshes with distorted cells.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include "../tests.h"


template <int dim>
Tensor<1, dim>
polynomial(const Point<dim> &p, const unsigned int degree)
{
  Tensor<1, dim> v;
  for (unsigned int c = 0; c < dim; ++c)
    {
      v[c] = 1. + c;
      for (unsigned int d = 0; d < dim; ++d)
        v[c] += std::pow(p[d] + 0.3 * c, std::min(degree, d + c + 1));
    }
  return v;
}



template <int dim>
void
test(const unsigned int degree, const bool ball)
{
  Triangulation<dim> tria;
  if (ball)
    {
      Triangulation<dim> hex;
      GridGenerator::hyper_ball(hex);
      GridGenerator::convert_hypercube_to_simplex_mesh(hex, tria);
    }
  else
    {
      GridGenerator::subdivided_hyper_cube_with_simplices(tria, 3);
      GridTools::distort_random(0.2, tria, false, 1);
    }

  const FE_SimplexBDM<dim> fe(degree);
  const MappingFE<dim>     mapping(FE_SimplexP<dim>(1));
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const FEValuesExtractors::Vector velocity(0);

  // jump of the normal component of a finite element function
  const QGaussSimplex<dim - 1> face_quadrature(degree + 1);
  const UpdateFlags            face_flags =
    update_values | update_quadrature_points | update_normal_vectors;
  FEFaceValues<dim> fe_face_values(mapping, fe, face_quadrature, face_flags);
  FEFaceValues<dim> fe_face_values_neighbor(mapping,
                                            fe,
                                            face_quadrature,
                                            face_flags);
  std::vector<Tensor<1, dim>> values(face_quadrature.size()),
    values_neighbor(face_quadrature.size());
  const auto max_normal_jump = [&](const Vector<double> &u) {
    double result = 0.;
    for (const auto &cell : dof_handler.active_cell_iterators())
      for (const auto f : cell->face_indices())
        if (!cell->at_boundary(f))
          {
            fe_face_values.reinit(cell, f);
            fe_face_values_neighbor.reinit(cell->neighbor(f),
                                           cell->neighbor_of_neighbor(f));
            fe_face_values[velocity].get_function_values(u, values);
            fe_face_values_neighbor[velocity].get_function_values(
              u, values_neighbor);
            for (const unsigned int q :
                 fe_face_values.quadrature_point_indices())
              for (const unsigned int r :
                   fe_face_values_neighbor.quadrature_point_indices())
                if (fe_face_values.quadrature_point(q).distance(
                      fe_face_values_neighbor.quadrature_point(r)) < 1e-12)
                  result = std::max(result,
                                    std::abs((values[q] - values_neighbor[r]) *
                                             fe_face_values.normal_vector(q)));
          }
    return result;
  };

  unsigned int n_odd_orientations = 0;
  for (const auto &cell : tria.active_cell_iterators())
    for (const auto f : cell->face_indices())
      if (cell->combined_face_orientation(f) % 2 == 1)
        ++n_odd_orientations;

  Vector<double> random(dof_handler.n_dofs());
  for (auto &v : random)
    v = random_value<double>(-1., 1.);

  // L2 projection of a polynomial of degree k
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity;
  sparsity.copy_from(dsp);
  SparseMatrix<double> mass(sparsity);
  Vector<double>       projection(dof_handler.n_dofs());

  const QGaussSimplex<dim> quadrature(degree + 2);
  FEValues<dim>            fe_values(mapping,
                                     fe,
                                     quadrature,
                                     update_values | update_quadrature_points |
                                       update_JxW_values);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell->get_dof_indices(dof_indices);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        for (const unsigned int i : fe_values.dof_indices())
          {
            const Tensor<1, dim> phi_i = fe_values[velocity].value(i, q);
            for (const unsigned int j : fe_values.dof_indices())
              mass.add(dof_indices[i],
                       dof_indices[j],
                       phi_i * fe_values[velocity].value(j, q) *
                         fe_values.JxW(q));
            projection(dof_indices[i]) +=
              phi_i * polynomial(fe_values.quadrature_point(q), degree) *
              fe_values.JxW(q);
          }
    }
  SparseDirectUMFPACK solver;
  solver.initialize(mass);
  solver.solve(projection);

  double                      error = 0.;
  std::vector<Tensor<1, dim>> cell_values(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      fe_values[velocity].get_function_values(projection, cell_values);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        error +=
          (cell_values[q] - polynomial(fe_values.quadrature_point(q), degree))
            .norm_square() *
          fe_values.JxW(q);
    }

  deallog << fe.get_name() << (ball ? " ball" : " cube")
          << " n_dofs=" << dof_handler.n_dofs()
          << " odd_orientations=" << (n_odd_orientations > 0 ? "yes" : "no")
          << " normal_jump_random="
          << (max_normal_jump(random) < 1e-10 ? "ok" : "FAILED")
          << " projection_error="
          << (std::sqrt(error) < 1e-10 ? "ok" : "FAILED") << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    for (const bool ball : {false, true})
      {
        test<2>(degree, ball);
        test<3>(degree, ball);
      }
}
