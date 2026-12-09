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

#ifndef dealii_fe_simplex_bdm_h
#define dealii_fe_simplex_bdm_h

#include <deal.II/base/config.h>

#include <deal.II/base/mutex.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/fe_poly_tensor.h>

#include <vector>

DEAL_II_NAMESPACE_OPEN

/**
 * The Brezzi-Douglas-Marini element on triangles and tetrahedra. The shape
 * functions span the full vector-valued polynomial space $P_k^d$ of degree
 * $k \geq 1$ and are mapped by the contravariant Piola transformation, such
 * that the normal component is continuous across faces. Together with
 * FE_SimplexDGP of degree $k-1$ for the pressure, the divergence of the
 * velocity space equals the pressure space on affine cells.
 *
 * The degrees of freedom are
 * - on each face, the normal component at the points of the equispaced
 *   lattice of degree $k$ on the face, where the normal is scaled with the
 *   ratio of the face area to the area of the reference face, such that the
 *   degrees of freedom of two neighboring cells describe the same normal flux
 *   independent of which reference face the shared face corresponds to;
 * - in the interior, the moments against the Nedelec space of the first kind
 *   of degree $k-1$ (none for $k=1$).
 *
 * With these degrees of freedom, the interpolation commutes with the
 * divergence: $\nabla\cdot \Pi_h u = P_{k-1} \nabla \cdot u$ on the reference
 * cell.
 *
 * Faces of neighboring cells may be seen in different orientations. The
 * face degrees of freedom are permuted like the face lattice points and
 * change their sign whenever the orientation of a face with respect to a
 * cell is a reflection, such that the normal of a degree of freedom is the
 * normal of the face as stored in the triangulation.
 *
 * @ingroup simplex
 */
template <int dim, int spacedim = dim>
class FE_SimplexBDM : public FE_PolyTensor<dim, spacedim>
{
public:
  /**
   * Constructor for the BDM element of degree @p degree, i.e., with shape
   * functions in $P_k^d$, $k$ = @p degree.
   */
  FE_SimplexBDM(const unsigned int degree);

  virtual std::string
  get_name() const override;

  virtual std::unique_ptr<FiniteElement<dim, spacedim>>
  clone() const override;

  virtual void
  convert_generalized_support_point_values_to_dof_values(
    const std::vector<Vector<double>> &support_point_values,
    std::vector<double>               &nodal_values) const override;

  /**
   * @copydoc dealii::FiniteElement::get_prolongation_matrix()
   *
   * @note Only implemented for RefinementCase::isotropic_refinement.
   */
  virtual const FullMatrix<double> &
  get_prolongation_matrix(
    const unsigned int         child,
    const RefinementCase<dim> &refinement_case =
      RefinementCase<dim>::isotropic_refinement) const override;

  /**
   * @copydoc dealii::FiniteElement::get_restriction_matrix()
   *
   * The restriction is the interpolation of the function on the children
   * into the element on the parent: point values of the normal component on
   * the faces are taken from the first child that contains the point (not
   * additive), the interior moments are summed over the children
   * (additive).
   *
   * @note Only implemented for RefinementCase::isotropic_refinement.
   */
  virtual const FullMatrix<double> &
  get_restriction_matrix(
    const unsigned int         child,
    const RefinementCase<dim> &refinement_case =
      RefinementCase<dim>::isotropic_refinement) const override;

  virtual FiniteElementDomination::Domination
  compare_for_domination(const FiniteElement<dim, spacedim> &fe_other,
                         const unsigned int codim = 0) const override;

  virtual unsigned int
  face_to_cell_index(const unsigned int                 face_dof_index,
                     const unsigned int                 face,
                     const types::geometric_orientation combined_orientation =
                       numbers::default_geometric_orientation) const override;

private:
  /**
   * Scaled outward normals of the faces of the reference cell, see the
   * class documentation.
   */
  std::vector<Tensor<1, dim>> scaled_face_normals;

  /**
   * Number of generalized support points on each face.
   */
  unsigned int n_face_points;

  /**
   * Quadrature weights of the interior generalized support points.
   */
  std::vector<double> interior_weights;

  /**
   * Values of the Nedelec test functions of the interior moments at the
   * interior generalized support points, indexed by [moment][point].
   */
  std::vector<std::vector<Tensor<1, dim>>> interior_test_functions;

  /**
   * Coefficients of the Nedelec test functions of the interior moments with
   * respect to the list of candidates, indexed by [moment][candidate]. The
   * test functions are orthonormal in $L^2$ on the reference cell, which
   * keeps the interior shape functions well conditioned.
   */
  std::vector<std::vector<double>> interior_test_function_coefficients;

  /**
   * Mutex for the lazy computation of the prolongation matrices.
   */
  mutable Threads::Mutex prolongation_matrix_mutex;

  /**
   * Mutex for the lazy computation of the restriction matrices.
   */
  mutable Threads::Mutex restriction_matrix_mutex;
};

DEAL_II_NAMESPACE_CLOSE

#endif
