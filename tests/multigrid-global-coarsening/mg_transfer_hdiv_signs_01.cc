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


// MGTwoLevelTransfer with FE_RaviartThomasNodal on a 2d ball and on 3d meshes
// with non-standard face orientations, where the shape functions of
// neighboring cells carry different signs: the prolongation of a random coarse
// vector has the same values as the coarse function, and the restriction is the
// transpose of the prolongation. Checked for the geometric transfer between
// levels, the geometric transfer between two triangulations with hanging nodes,
// and the polynomial transfer.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

#include "../tests.h"

using VectorType = LinearAlgebra::distributed::Vector<double>;



template <int dim>
void
create_mesh(Triangulation<dim> &tria, const unsigned int variant)
{
  // 2d meshes with non-standard line orientations cannot be refined
  if constexpr (dim == 2)
    {
      GridGenerator::hyper_ball(tria);
      tria.reset_all_manifolds();
    }
  else
    GridGenerator::non_standard_orientation_mesh(
      tria, variant % 2 == 0, variant % 3 == 0, variant % 4 != 0, true);
}



template <int dim>
void
initialize_vector(VectorType            &vector,
                  const DoFHandler<dim> &dof_handler,
                  const unsigned int     level)
{
  if (level == numbers::invalid_unsigned_int)
    vector.reinit(dof_handler.locally_owned_dofs(),
                  DoFTools::extract_locally_relevant_dofs(dof_handler),
                  MPI_COMM_SELF);
  else
    vector.reinit(dof_handler.locally_owned_mg_dofs(level),
                  DoFTools::extract_locally_relevant_level_dofs(dof_handler,
                                                                level),
                  MPI_COMM_SELF);
}



// largest difference between the fine function on cell_fine and the coarse
// function on cell_coarse, which contains cell_fine, at quadrature points
template <int dim>
double
compare_values(const typename DoFHandler<dim>::cell_iterator &cell_fine,
               const VectorType                              &fine,
               const typename DoFHandler<dim>::cell_iterator &cell_coarse,
               const VectorType                              &coarse,
               const bool                                     level)
{
  const MappingQ<dim>              mapping(1);
  const FEValuesExtractors::Vector velocity(0);
  const auto                      &fe_fine   = cell_fine->get_fe();
  const auto                      &fe_coarse = cell_coarse->get_fe();

  FEValues<dim> fe_values_fine(mapping,
                               fe_fine,
                               QGauss<dim>(fe_fine.degree + 1),
                               update_values | update_quadrature_points);
  fe_values_fine.reinit(cell_fine);
  std::vector<Point<dim>> coarse_points;
  for (const unsigned int q : fe_values_fine.quadrature_point_indices())
    coarse_points.push_back(
      mapping.transform_real_to_unit_cell(cell_coarse,
                                          fe_values_fine.quadrature_point(q)));
  FEValues<dim> fe_values_coarse(mapping,
                                 fe_coarse,
                                 Quadrature<dim>(coarse_points),
                                 update_values);
  fe_values_coarse.reinit(cell_coarse);

  std::vector<types::global_dof_index> dofs_fine(fe_fine.n_dofs_per_cell());
  std::vector<types::global_dof_index> dofs_coarse(fe_coarse.n_dofs_per_cell());
  if (level)
    {
      cell_fine->get_mg_dof_indices(dofs_fine);
      cell_coarse->get_mg_dof_indices(dofs_coarse);
    }
  else
    {
      cell_fine->get_dof_indices(dofs_fine);
      cell_coarse->get_dof_indices(dofs_coarse);
    }

  double error = 0.;
  for (const unsigned int q : fe_values_fine.quadrature_point_indices())
    {
      Tensor<1, dim> value_fine, value_coarse;
      for (const unsigned int i : fe_values_fine.dof_indices())
        value_fine += fine(dofs_fine[i]) * fe_values_fine[velocity].value(i, q);
      for (const unsigned int i : fe_values_coarse.dof_indices())
        value_coarse +=
          coarse(dofs_coarse[i]) * fe_values_coarse[velocity].value(i, q);
      error = std::max(error, (value_fine - value_coarse).norm());
    }
  return error;
}



// prolongate a random coarse vector and compare with the coarse function on
// all pairs of fine and coarse cells given by @p cell_pairs; check that the
// restriction is the transpose of the prolongation
template <int dim>
void
check_transfer(
  const MGTwoLevelTransfer<dim, VectorType> &transfer,
  const DoFHandler<dim>                     &dof_fine,
  const DoFHandler<dim>                     &dof_coarse,
  const AffineConstraints<double>           &constraints_fine,
  const AffineConstraints<double>           &constraints_coarse,
  const unsigned int                         level_fine,
  const unsigned int                         level_coarse,
  const std::vector<std::pair<typename DoFHandler<dim>::cell_iterator,
                              typename DoFHandler<dim>::cell_iterator>>
                    &cell_pairs,
  const std::string &label)
{
  VectorType coarse, fine;
  initialize_vector(coarse, dof_coarse, level_coarse);
  initialize_vector(fine, dof_fine, level_fine);

  for (unsigned int i = 0; i < coarse.size(); ++i)
    coarse(i) = random_value<double>(-1., 1.);
  constraints_coarse.distribute(coarse);
  transfer.prolongate_and_add(fine, coarse);
  constraints_fine.distribute(fine);
  coarse.update_ghost_values();
  fine.update_ghost_values();

  double error = 0., norm = 0.;
  for (const auto &[cell_fine, cell_coarse] : cell_pairs)
    {
      error = std::max(error,
                       compare_values<dim>(cell_fine,
                                           fine,
                                           cell_coarse,
                                           coarse,
                                           level_fine !=
                                             numbers::invalid_unsigned_int));
      norm  = std::max(norm, coarse.linfty_norm());
    }

  // transpose: (v_f, P u_c) = (R v_f, u_c) on unconstrained vectors
  VectorType u_c, v_f, Pu, Rv;
  initialize_vector(u_c, dof_coarse, level_coarse);
  initialize_vector(Rv, dof_coarse, level_coarse);
  initialize_vector(v_f, dof_fine, level_fine);
  initialize_vector(Pu, dof_fine, level_fine);
  for (unsigned int i = 0; i < u_c.size(); ++i)
    u_c(i) =
      constraints_coarse.is_constrained(i) ? 0. : random_value<double>(-1., 1.);
  for (unsigned int i = 0; i < v_f.size(); ++i)
    v_f(i) =
      constraints_fine.is_constrained(i) ? 0. : random_value<double>(-1., 1.);
  transfer.prolongate_and_add(Pu, u_c);
  transfer.restrict_and_add(Rv, v_f);
  const double a = v_f * Pu, b = Rv * u_c;

  deallog << label << " " << dof_fine.get_fe().get_name()
          << " values: " << (error < 1e-10 * norm ? "ok" : "FAILED")
          << ", transpose: "
          << (std::abs(a - b) < 1e-10 * std::abs(a) ? "ok" : "FAILED")
          << std::endl;
}



template <int dim>
bool
has_sign_changes(const DoFHandler<dim> &dof_handler)
{
  std::vector<double> signs;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      FETools::get_dof_sign_changes(cell->get_fe(),
                                    typename Triangulation<dim>::cell_iterator(
                                      cell),
                                    signs);
      for (const double s : signs)
        if (s < 0.)
          return true;
    }
  return false;
}



template <int dim>
void
test_levels(const unsigned int degree, const unsigned int variant)
{
  Triangulation<dim> tria(
    Triangulation<dim>::limit_level_difference_at_vertices);
  create_mesh(tria, variant);
  tria.refine_global(1);

  const FE_RaviartThomasNodal<dim> fe(degree);
  DoFHandler<dim>                  dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  dof_handler.distribute_mg_dofs();

  AffineConstraints<double> constraints;
  constraints.close();
  MGTwoLevelTransfer<dim, VectorType> transfer;
  transfer.reinit_geometric_transfer(
    dof_handler, dof_handler, constraints, constraints, 1, 0);

  std::vector<std::pair<typename DoFHandler<dim>::cell_iterator,
                        typename DoFHandler<dim>::cell_iterator>>
    cell_pairs;
  for (const auto &cell : dof_handler.cell_iterators_on_level(0))
    for (const auto &child : cell->child_iterators())
      cell_pairs.emplace_back(child, cell);

  check_transfer<dim>(transfer,
                      dof_handler,
                      dof_handler,
                      constraints,
                      constraints,
                      1,
                      0,
                      cell_pairs,
                      "levels");
}



template <int dim>
void
create_fine_mesh(Triangulation<dim> &tria, const unsigned int variant)
{
  create_mesh(tria, variant);
  tria.refine_global(1);
  tria.begin_active()->set_refine_flag();
  tria.execute_coarsening_and_refinement();
}



template <int dim>
void
test_active(const unsigned int degree, const unsigned int variant)
{
  Triangulation<dim> tria_fine, tria_coarse;
  create_fine_mesh(tria_fine, variant);
  create_fine_mesh(tria_coarse, variant);
  for (const auto &cell : tria_coarse.active_cell_iterators())
    cell->set_coarsen_flag();
  tria_coarse.execute_coarsening_and_refinement();

  const FE_RaviartThomasNodal<dim> fe(degree);
  DoFHandler<dim>                  dof_fine(tria_fine), dof_coarse(tria_coarse);
  dof_fine.distribute_dofs(fe);
  dof_coarse.distribute_dofs(fe);

  AffineConstraints<double> constraints_fine, constraints_coarse;
  DoFTools::make_hanging_node_constraints(dof_fine, constraints_fine);
  constraints_fine.close();
  DoFTools::make_hanging_node_constraints(dof_coarse, constraints_coarse);
  constraints_coarse.close();

  MGTwoLevelTransfer<dim, VectorType> transfer;
  transfer.reinit_geometric_transfer(dof_fine,
                                     dof_coarse,
                                     constraints_fine,
                                     constraints_coarse);

  std::vector<std::pair<typename DoFHandler<dim>::cell_iterator,
                        typename DoFHandler<dim>::cell_iterator>>
    cell_pairs;
  for (const auto &cell : dof_coarse.active_cell_iterators())
    {
      const typename DoFHandler<dim>::cell_iterator cell_fine(
        *tria_fine.create_cell_iterator(cell->id()), &dof_fine);
      if (cell_fine->has_children())
        for (const auto &child : cell_fine->child_iterators())
          cell_pairs.emplace_back(child, cell);
      else
        cell_pairs.emplace_back(cell_fine, cell);
    }

  check_transfer<dim>(transfer,
                      dof_fine,
                      dof_coarse,
                      constraints_fine,
                      constraints_coarse,
                      numbers::invalid_unsigned_int,
                      numbers::invalid_unsigned_int,
                      cell_pairs,
                      std::string("active, signs: ") +
                        (has_sign_changes(dof_fine) ? "yes" : "no"));
}



template <int dim>
void
test_polynomial(const unsigned int degree, const unsigned int variant)
{
  Triangulation<dim> tria;
  create_fine_mesh(tria, variant);

  const FE_RaviartThomasNodal<dim> fe_fine(degree), fe_coarse(degree - 1);
  DoFHandler<dim>                  dof_fine(tria), dof_coarse(tria);
  dof_fine.distribute_dofs(fe_fine);
  dof_coarse.distribute_dofs(fe_coarse);

  AffineConstraints<double> constraints_fine, constraints_coarse;
  DoFTools::make_hanging_node_constraints(dof_fine, constraints_fine);
  constraints_fine.close();
  DoFTools::make_hanging_node_constraints(dof_coarse, constraints_coarse);
  constraints_coarse.close();

  MGTwoLevelTransfer<dim, VectorType> transfer;
  transfer.reinit_polynomial_transfer(dof_fine,
                                      dof_coarse,
                                      constraints_fine,
                                      constraints_coarse);

  std::vector<std::pair<typename DoFHandler<dim>::cell_iterator,
                        typename DoFHandler<dim>::cell_iterator>>
    cell_pairs;
  for (const auto &cell : dof_coarse.active_cell_iterators())
    cell_pairs.emplace_back(typename DoFHandler<dim>::cell_iterator(*cell,
                                                                    &dof_fine),
                            cell);

  check_transfer<dim>(transfer,
                      dof_fine,
                      dof_coarse,
                      constraints_fine,
                      constraints_coarse,
                      numbers::invalid_unsigned_int,
                      numbers::invalid_unsigned_int,
                      cell_pairs,
                      "polynomial");
}



int
main()
{
  initlog();

  for (unsigned int degree = 0; degree < 3; ++degree)
    {
      test_levels<2>(degree, 0);
      test_active<2>(degree, 0);
      if (degree > 0)
        test_polynomial<2>(degree, 0);
    }
  for (unsigned int variant = 0; variant < 2; ++variant)
    for (unsigned int degree = 0; degree < 2; ++degree)
      {
        test_levels<3>(degree, variant);
        test_active<3>(degree, variant);
        if (degree > 0)
          test_polynomial<3>(degree, variant);
      }
}
