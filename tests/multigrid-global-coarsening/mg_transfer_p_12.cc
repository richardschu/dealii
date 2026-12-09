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


/**
 * Test MGTwoLevelTransfer::interpolate() set up with MatrixFree objects: the
 * source vector keeps its ghost state, i.e., a source vector with imported
 * ghost values can still be read in a cell loop afterwards, and the result
 * does not depend on the ghost state of the source vector.
 */

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/matrix_free/matrix_free.h>

#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

#include "../tests.h"

using namespace dealii;

template <int dim, typename Number>
void
do_test(const FiniteElement<dim> &fe_fine,
        const FiniteElement<dim> &fe_coarse,
        const Triangulation<dim> &tria)
{
  deallog << "Testing " << fe_fine.get_name() << " <-> " << fe_coarse.get_name()
          << std::endl;

  DoFHandler<dim> dof_handler_fine(tria);
  dof_handler_fine.distribute_dofs(fe_fine);

  DoFHandler<dim> dof_handler_coarse(tria);
  dof_handler_coarse.distribute_dofs(fe_coarse);

  AffineConstraints<Number> constraints_coarse =
    DoFTools::make_default_constraints<Number>(dof_handler_coarse);
  constraints_coarse.close();

  AffineConstraints<Number> constraints_fine =
    DoFTools::make_default_constraints<Number>(dof_handler_fine);
  constraints_fine.close();

  MappingQ1<dim>          mapping;
  MatrixFree<dim, Number> mf_coarse, mf_fine;
  mf_coarse.reinit(mapping,
                   dof_handler_coarse,
                   constraints_coarse,
                   QGauss<dim>(1),
                   typename MatrixFree<dim, Number>::AdditionalData());
  mf_fine.reinit(mapping,
                 dof_handler_fine,
                 constraints_fine,
                 QGauss<dim>(1),
                 typename MatrixFree<dim, Number>::AdditionalData());
  MGTwoLevelTransfer<dim, LinearAlgebra::distributed::Vector<Number>> transfer;
  transfer.reinit(mf_fine, 0, mf_coarse, 0);

  LinearAlgebra::distributed::Vector<Number> vec_fine, vec_coarse,
    vec_coarse_ghosted;
  mf_fine.initialize_dof_vector(vec_fine);
  mf_coarse.initialize_dof_vector(vec_coarse);
  mf_coarse.initialize_dof_vector(vec_coarse_ghosted);

  for (auto &d : vec_fine)
    d = random_value<double>();

  transfer.interpolate(vec_coarse, vec_fine);
  deallog << "Source vector without ghost values, after interpolate(): "
          << (vec_fine.has_ghost_elements() ? "with" : "without")
          << " ghost values" << std::endl;

  vec_fine.update_ghost_values();
  transfer.interpolate(vec_coarse_ghosted, vec_fine);
  deallog << "Source vector with ghost values, after interpolate(): "
          << (vec_fine.has_ghost_elements() ? "with" : "without")
          << " ghost values" << std::endl;

  vec_coarse_ghosted -= vec_coarse;
  deallog << "Difference of results: " << vec_coarse_ghosted.l2_norm()
          << std::endl;
  deallog << std::endl;
}



template <int dim, typename Number>
void
test(int fe_degree_fine, int fe_degree_coarse)
{
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tria, -1., 1.);
  tria.refine_global(5 - dim);

  do_test<dim, Number>(FE_Q<dim>(fe_degree_fine),
                       FE_Q<dim>(fe_degree_coarse),
                       tria);
}



int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    all;

  deallog.precision(8);

  test<2, double>(2, 1);
  test<3, double>(2, 1);
}
