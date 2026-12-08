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


// FE_RaviartThomasNodal with hanging-node constraints: the normal component
// of a random function that satisfies the constraints is continuous across
// the faces between a refined and an unrefined cell.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include "../tests.h"


template <int dim>
void
test(const unsigned int degree)
{
  Triangulation<dim> tria;
  GridGenerator::hyper_ball(tria);
  tria.reset_all_manifolds();
  tria.refine_global(1);
  tria.begin_active()->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const FE_RaviartThomasNodal<dim> fe(degree);
  DoFHandler<dim>                  dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  constraints.close();

  Vector<double> solution(dof_handler.n_dofs());
  for (auto &v : solution)
    v = random_value<double>(-1., 1.);
  constraints.distribute(solution);

  const MappingQ<dim>              mapping(1);
  const QGauss<dim - 1>            face_quadrature(degree + 2);
  const FEValuesExtractors::Vector velocity(0);
  FEFaceValues<dim> fe_face_values(mapping,
                                   fe,
                                   face_quadrature,
                                   update_values | update_quadrature_points |
                                     update_normal_vectors);
  std::vector<Tensor<1, dim>> values(face_quadrature.size()),
    values_neighbor(face_quadrature.size());

  double max_jump = 0., max_value = 0.;
  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (!cell->at_boundary(f) && cell->neighbor(f)->level() < cell->level())
        {
          fe_face_values.reinit(cell, f);
          fe_face_values[velocity].get_function_values(solution, values);

          const auto              neighbor = cell->neighbor(f);
          std::vector<Point<dim>> points;
          for (const unsigned int q : fe_face_values.quadrature_point_indices())
            points.push_back(mapping.transform_real_to_unit_cell(
              neighbor, fe_face_values.quadrature_point(q)));
          FEValues<dim> fe_values_neighbor(mapping,
                                           fe,
                                           Quadrature<dim>(points),
                                           update_values);
          fe_values_neighbor.reinit(neighbor);
          fe_values_neighbor[velocity].get_function_values(solution,
                                                           values_neighbor);

          for (const unsigned int q : fe_face_values.quadrature_point_indices())
            {
              max_jump  = std::max(max_jump,
                                   std::abs((values[q] - values_neighbor[q]) *
                                            fe_face_values.normal_vector(q)));
              max_value = std::max(max_value, values[q].norm());
            }
        }

  deallog << fe.get_name() << " normal jump at hanging faces: "
          << (max_jump < 1e-12 * max_value ? "ok" : "FAILED") << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 0; degree < 3; ++degree)
    test<2>(degree);
  for (unsigned int degree = 0; degree < 2; ++degree)
    test<3>(degree);
}
