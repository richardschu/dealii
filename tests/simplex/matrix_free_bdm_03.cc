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


// MatrixFree::loop() with face integrals for FE_SimplexBDM on a
// parallel::fullydistributed::Triangulation: an inner face between two locally
// owned cells writes into the degrees of freedom of both cells, some of which
// can be ghosts. The result of the loop must equal the one of a loop over all
// faces with a single compress() at the end.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include "../tests.h"


template <int dim>
void
test(const unsigned int n_refinements)
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  Triangulation<dim> serial_tria;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial_tria, 2);
  serial_tria.refine_global(n_refinements);
  GridTools::partition_triangulation(Utilities::MPI::n_mpi_processes(comm),
                                     serial_tria);
  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_tria, comm));

  const FE_SimplexBDM<dim> fe(2);
  const MappingFE<dim>     mapping{FE_SimplexP<dim>(1)};
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  AffineConstraints<double> constraints(dof_handler.locally_owned_dofs(),
                                        DoFTools::extract_locally_relevant_dofs(
                                          dof_handler));
  constraints.close();

  using VectorType = LinearAlgebra::distributed::Vector<double>;
  typename MatrixFree<dim, double>::AdditionalData data;
  data.mapping_update_flags_inner_faces    = update_values | update_JxW_values;
  data.mapping_update_flags_boundary_faces = update_values | update_JxW_values;
  MatrixFree<dim, double> matrix_free;
  matrix_free.reinit(
    mapping, dof_handler, constraints, QGaussSimplex<dim>(3), data);

  VectorType src, dst, reference;
  matrix_free.initialize_dof_vector(src);
  matrix_free.initialize_dof_vector(dst);
  matrix_free.initialize_dof_vector(reference);
  for (const types::global_dof_index i : src.locally_owned_elements())
    src(i) = random_value<double>(-1., 1.);

  // face mass matrix of the jumps
  const auto inner_face_operation =
    [](const MatrixFree<dim, double>               &matrix_free,
       VectorType                                  &dst,
       const VectorType                            &src,
       const std::pair<unsigned int, unsigned int> &range) {
      FEFaceEvaluation<dim, -1, 0, dim, double> phi_m(matrix_free, true),
        phi_p(matrix_free, false);
      for (unsigned int face = range.first; face < range.second; ++face)
        {
          phi_m.reinit(face);
          phi_p.reinit(face);
          phi_m.gather_evaluate(src, EvaluationFlags::values);
          phi_p.gather_evaluate(src, EvaluationFlags::values);
          for (const unsigned int q : phi_m.quadrature_point_indices())
            {
              const auto jump = phi_m.get_value(q) - phi_p.get_value(q);
              phi_m.submit_value(jump, q);
              phi_p.submit_value(-jump, q);
            }
          phi_m.integrate_scatter(EvaluationFlags::values, dst);
          phi_p.integrate_scatter(EvaluationFlags::values, dst);
        }
    };

  matrix_free.template loop<VectorType, VectorType>(
    [](const MatrixFree<dim, double> &,
       VectorType &,
       const VectorType &,
       const std::pair<unsigned int, unsigned int> &) {},
    inner_face_operation,
    [](const MatrixFree<dim, double> &,
       VectorType &,
       const VectorType &,
       const std::pair<unsigned int, unsigned int> &) {},
    dst,
    src,
    true);

  src.update_ghost_values();
  inner_face_operation(matrix_free,
                       reference,
                       src,
                       std::make_pair(0u, matrix_free.n_inner_face_batches()));
  reference.compress(VectorOperation::add);

  dst -= reference;
  deallog << dim << "d: difference "
          << (dst.linfty_norm() < 1e-12 * reference.linfty_norm() ? "ok" :
                                                                    "FAILED")
          << std::endl;
}



int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  MPILogInitAll                    log;

  test<2>(2);
  test<3>(1);
}
