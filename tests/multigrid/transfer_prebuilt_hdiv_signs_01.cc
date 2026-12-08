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


// MGTransferPrebuilt with FE_SimplexBDM on meshes where the faces of parents
// and children are seen in all orientations: the prolongation of a random
// level vector has the same values on the children as on the parent.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <deal.II/multigrid/mg_transfer.h>

#include "../tests.h"


template <int dim>
void
test(const unsigned int degree)
{
  Triangulation<dim> hex;
  Triangulation<dim> tria(
    Triangulation<dim>::limit_level_difference_at_vertices);
  GridGenerator::hyper_ball(hex);
  GridGenerator::convert_hypercube_to_simplex_mesh(hex, tria);
  tria.refine_global(1);

  const FE_SimplexBDM<dim> fe(degree);
  const MappingFE<dim>     mapping(FE_SimplexP<dim>(1));
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  dof_handler.distribute_mg_dofs();

  MGTransferPrebuilt<Vector<double>> transfer;
  transfer.build(dof_handler);

  Vector<double> coarse(dof_handler.n_dofs(0)), fine(dof_handler.n_dofs(1));
  for (auto &v : coarse)
    v = random_value<double>(-1., 1.);
  transfer.prolongate(1, fine, coarse);

  // evaluate both functions at the quadrature points of the children
  const QGaussSimplex<dim>         quadrature(degree + 1);
  const FEValuesExtractors::Vector velocity(0);
  FEValues<dim> fe_values_child(mapping,
                                fe,
                                quadrature,
                                update_values | update_quadrature_points);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  double                               max_error = 0., max_value = 0.;
  for (const auto &cell : dof_handler.cell_iterators_on_level(0))
    for (const auto &child : cell->child_iterators())
      {
        fe_values_child.reinit(child);
        child->get_mg_dof_indices(dof_indices);
        std::vector<Point<dim>> parent_points;
        for (const unsigned int q : fe_values_child.quadrature_point_indices())
          parent_points.push_back(mapping.transform_real_to_unit_cell(
            cell, fe_values_child.quadrature_point(q)));
        FEValues<dim> fe_values_parent(mapping,
                                       fe,
                                       Quadrature<dim>(parent_points),
                                       update_values);
        fe_values_parent.reinit(cell);
        std::vector<types::global_dof_index> parent_dof_indices(
          fe.n_dofs_per_cell());
        cell->get_mg_dof_indices(parent_dof_indices);

        for (const unsigned int q : fe_values_child.quadrature_point_indices())
          {
            Tensor<1, dim> value_child, value_parent;
            for (const unsigned int i : fe_values_child.dof_indices())
              {
                value_child +=
                  fine(dof_indices[i]) * fe_values_child[velocity].value(i, q);
                value_parent += coarse(parent_dof_indices[i]) *
                                fe_values_parent[velocity].value(i, q);
              }
            max_error =
              std::max(max_error, (value_child - value_parent).norm());
            max_value = std::max(max_value, value_parent.norm());
          }
      }

  deallog << fe.get_name() << " relative error "
          << (max_error < 1e-10 * max_value ? "ok" : "FAILED") << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    {
      test<2>(degree);
      test<3>(degree);
    }
}
