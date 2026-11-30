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

// Transfer vector fields with H(div) and H(curl) conforming elements to a
// globally refined mesh, on meshes where some degrees of freedom change sign
// because of the orientation of faces and lines. The cells are straight, such
// that the finite element space on the refined mesh contains the one on the
// coarse mesh and the transferred function is the original one: the L2 errors
// with respect to the interpolated smooth field have to be equal. The transfer
// uses SolutionTransfer. For FE_Nedelec, whose restriction matrices are a left
// inverse of the prolongation matrices,
// VectorTools::interpolate_to_different_mesh() transfers to the refined mesh
// and back, which has to give the original values of the degrees of freedom.
// All of this requires the transfer to take the sign changes into account.

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nedelec.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "../test_grids.h"


template <int dim>
class SmoothField : public Function<dim>
{
public:
  SmoothField(const unsigned int n_components)
    : Function<dim>(n_components)
  {}

  double
  value(const Point<dim> &p, const unsigned int component) const override
  {
    if (component == 0)
      return std::sin(2. * p[0] + p[1]) + p[dim - 1] * p[dim - 1];
    else if (component == 1)
      return std::cos(p[0] - 3. * p[1]) * (1. + p[dim - 1]);
    else if (component == 2 && dim == 3)
      return std::exp(0.5 * p[0]) * std::sin(p[1] + 2. * p[2]);
    else
      return 1. + p[0] * p[1];
  }
};



void
create_rotated_cube(Triangulation<3> &tria)
{
  Triangulation<3> cube;
  GridGenerator::subdivided_hyper_cube(cube, 3);
  auto [vertices, cells, subcell_data] =
    GridTools::get_coarse_mesh_description(cube);
  const auto   rots    = TestGrids::hypercube_rotations();
  unsigned int counter = 0;
  for (auto &cell : cells)
    TestGrids::rotate_cell(cell, rots[(7 * counter++ + 3) % rots.size()]);
  tria.create_triangulation(vertices, cells, SubCellData());
}



template <int dim>
double
compute_error(const DoFHandler<dim> &dof_handler,
              const Vector<double>  &solution,
              const Function<dim>   &function)
{
  Vector<double> cellwise_error(
    dof_handler.get_triangulation().n_active_cells());
  VectorTools::integrate_difference(dof_handler,
                                    solution,
                                    function,
                                    cellwise_error,
                                    QGauss<dim>(dof_handler.get_fe().degree +
                                                3),
                                    VectorTools::L2_norm);
  return VectorTools::compute_global_error(dof_handler.get_triangulation(),
                                           cellwise_error,
                                           VectorTools::L2_norm);
}



// Transfer with SolutionTransfer to the globally refined mesh.
template <int dim>
void
test_solution_transfer(const Triangulation<dim> &coarse_tria,
                       const FiniteElement<dim> &fe)
{
  Triangulation<dim> tria;
  tria.copy_triangulation(coarse_tria);
  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const SmoothField<dim> function(fe.n_components());
  Vector<double>         coarse_solution(dof_handler.n_dofs());
  VectorTools::interpolate(dof_handler, function, coarse_solution);
  const double coarse_error =
    compute_error(dof_handler, coarse_solution, function);

  SolutionTransfer<dim> solution_transfer(dof_handler);
  tria.set_all_refine_flags();
  tria.prepare_coarsening_and_refinement();
  solution_transfer.prepare_for_coarsening_and_refinement(coarse_solution);
  tria.execute_coarsening_and_refinement();
  dof_handler.distribute_dofs(fe);
  Vector<double> fine_solution(dof_handler.n_dofs());
  solution_transfer.interpolate(fine_solution);

  deallog << "  " << std::left << std::setw(48) << fe.get_name()
          << " L2 error coarse " << std::scientific << std::setprecision(3)
          << coarse_error << ", refined "
          << compute_error(dof_handler, fine_solution, function)
          << std::defaultfloat << std::endl;
}



// Transfer with VectorTools::interpolate_to_different_mesh() to the globally
// refined mesh and back to the coarse mesh.
template <int dim>
void
test_round_trip(const Triangulation<dim> &coarse_tria,
                const FiniteElement<dim> &fe)
{
  Triangulation<dim> fine_tria;
  fine_tria.copy_triangulation(coarse_tria);
  fine_tria.refine_global(1);
  DoFHandler<dim> coarse_dof_handler(coarse_tria);
  coarse_dof_handler.distribute_dofs(fe);
  DoFHandler<dim> fine_dof_handler(fine_tria);
  fine_dof_handler.distribute_dofs(fe);

  const SmoothField<dim> function(fe.n_components());
  Vector<double>         coarse_solution(coarse_dof_handler.n_dofs());
  VectorTools::interpolate(coarse_dof_handler, function, coarse_solution);
  Vector<double> fine_solution(fine_dof_handler.n_dofs());
  VectorTools::interpolate_to_different_mesh(coarse_dof_handler,
                                             coarse_solution,
                                             fine_dof_handler,
                                             fine_solution);
  Vector<double> solution(coarse_dof_handler.n_dofs());
  VectorTools::interpolate_to_different_mesh(fine_dof_handler,
                                             fine_solution,
                                             coarse_dof_handler,
                                             solution);
  solution -= coarse_solution;

  deallog << "  " << std::left << std::setw(48) << fe.get_name()
          << " L2 error coarse " << std::scientific << std::setprecision(3)
          << compute_error(coarse_dof_handler, coarse_solution, function)
          << ", refined "
          << compute_error(fine_dof_handler, fine_solution, function)
          << ", back to coarse: max difference " << solution.linfty_norm()
          << std::defaultfloat << std::endl;
}



int
main()
{
  initlog();

  {
    // no manifold: the refined cells are straight
    Triangulation<2> tria;
    GridGenerator::hyper_ball_balanced(tria);
    tria.reset_all_manifolds();
    deallog << "hyper_ball_balanced, 2d" << std::endl;
    for (unsigned int degree = 0; degree < 3; ++degree)
      {
        test_solution_transfer(tria, FE_RaviartThomas<2>(degree));
        test_solution_transfer(tria, FE_RaviartThomasNodal<2>(degree));
        test_solution_transfer(
          tria,
          FESystem<2>(FE_RaviartThomas<2>(degree), 1, FE_DGQ<2>(degree), 1));
      }
  }
  {
    // in contrast to hyper_ball_balanced(), this mesh also has lines with
    // non-standard orientation, which change the signs of FE_Nedelec dofs
    Triangulation<3> tria;
    create_rotated_cube(tria);
    deallog << "cube with rotated cells, 3d" << std::endl;
    test_solution_transfer(tria, FE_RaviartThomas<3>(0));
    test_solution_transfer(tria, FE_RaviartThomasNodal<3>(0));
    test_solution_transfer(
      tria, FESystem<3>(FE_RaviartThomas<3>(0), 1, FE_DGQ<3>(0), 1));
    test_round_trip(tria, FE_Nedelec<3>(1));
  }
}
