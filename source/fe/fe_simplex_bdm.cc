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


#include <deal.II/base/array_view.h>
#include <deal.II/base/polynomials_barycentric.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor_polynomials_base.h>

#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_tools.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <memory>
#include <sstream>

DEAL_II_NAMESPACE_OPEN


namespace internal
{
  namespace FE_SimplexBDM
  {
    namespace
    {
      /**
       * The vector-valued polynomial space P_k^d on the reference simplex,
       * spanned by p_s e_c with the Lagrange basis p_s of FE_SimplexP. The
       * polynomial with index c * n_s + s is p_s e_c.
       */
      template <int dim>
      class Polynomials : public TensorPolynomialsBase<dim>
      {
      public:
        Polynomials(const unsigned int degree)
          : Polynomials(BarycentricPolynomials<dim>::get_fe_p_basis(degree),
                        degree)
        {}

        void
        evaluate(const Point<dim>            &unit_point,
                 std::vector<Tensor<1, dim>> &values,
                 std::vector<Tensor<2, dim>> &grads,
                 std::vector<Tensor<3, dim>> &grad_grads,
                 std::vector<Tensor<4, dim>> &third_derivatives,
                 std::vector<Tensor<5, dim>> &fourth_derivatives) const override
        {
          const unsigned int n_s = scalar.n();

          std::vector<double>         v(values.empty() ? 0 : n_s);
          std::vector<Tensor<1, dim>> g(grads.empty() ? 0 : n_s);
          std::vector<Tensor<2, dim>> gg(grad_grads.empty() ? 0 : n_s);
          std::vector<Tensor<3, dim>> t3(third_derivatives.empty() ? 0 : n_s);
          std::vector<Tensor<4, dim>> t4(fourth_derivatives.empty() ? 0 : n_s);
          scalar.evaluate(unit_point, v, g, gg, t3, t4);

          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int s = 0; s < n_s; ++s)
              {
                const unsigned int i = c * n_s + s;
                if (!values.empty())
                  {
                    values[i]    = Tensor<1, dim>();
                    values[i][c] = v[s];
                  }
                if (!grads.empty())
                  {
                    grads[i]    = Tensor<2, dim>();
                    grads[i][c] = g[s];
                  }
                if (!grad_grads.empty())
                  {
                    grad_grads[i]    = Tensor<3, dim>();
                    grad_grads[i][c] = gg[s];
                  }
                if (!third_derivatives.empty())
                  {
                    third_derivatives[i]    = Tensor<4, dim>();
                    third_derivatives[i][c] = t3[s];
                  }
                if (!fourth_derivatives.empty())
                  {
                    fourth_derivatives[i]    = Tensor<5, dim>();
                    fourth_derivatives[i][c] = t4[s];
                  }
              }
        }

        std::unique_ptr<TensorPolynomialsBase<dim>>
        clone() const override
        {
          return std::make_unique<Polynomials<dim>>(*this);
        }

        std::string
        name() const override
        {
          return "SimplexBDM";
        }

      private:
        Polynomials(const BarycentricPolynomials<dim> &scalar,
                    const unsigned int                 degree)
          : TensorPolynomialsBase<dim>(degree, dim * scalar.n())
          , scalar(scalar)
        {}

        BarycentricPolynomials<dim> scalar;
      };



      unsigned int
      binomial(const unsigned int n, const unsigned int k)
      {
        if (k > n)
          return 0;
        unsigned int r = 1;
        for (unsigned int i = 1; i <= k; ++i)
          r = r * (n - k + i) / i;
        return r;
      }



      std::vector<unsigned int>
      get_dpo_vector(const unsigned int dim, const unsigned int degree)
      {
        const unsigned int n_face = binomial(degree + dim - 1, dim - 1);
        const unsigned int n_cell =
          dim * binomial(degree + dim, dim) - (dim + 1) * n_face;
        std::vector<unsigned int> dpo(dim + 1, 0);
        dpo[dim - 1] = n_face;
        dpo[dim]     = n_cell;
        return dpo;
      }



      /**
       * The restriction of the face degrees of freedom (point values of the
       * normal component) is not additive, the one of the interior moments
       * is.
       */
      std::vector<bool>
      get_ria_vector(const unsigned int dim, const unsigned int degree)
      {
        const unsigned int n_face = binomial(degree + dim - 1, dim - 1);
        const unsigned int n_dofs = dim * binomial(degree + dim, dim);
        std::vector<bool>  ria(n_dofs, true);
        for (unsigned int i = 0; i < (dim + 1) * n_face; ++i)
          ria[i] = false;
        return ria;
      }



      /**
       * Exponents of all monomials of total degree @p degree in dim
       * variables, if @p homogeneous, otherwise of total degree at most
       * @p degree.
       */
      template <int dim>
      std::vector<std::array<unsigned int, dim>>
      monomial_exponents(const int degree, const bool homogeneous)
      {
        std::vector<std::array<unsigned int, dim>> result;
        if (degree < 0)
          return result;
        std::array<unsigned int, dim> a{};
        const auto recurse = [&](const auto        &self,
                                 const unsigned int d,
                                 const unsigned int remaining) -> void {
          if (d == dim - 1)
            {
              for (unsigned int e = 0; e <= remaining; ++e)
                if (!homogeneous || e == remaining)
                  {
                    a[d] = e;
                    result.push_back(a);
                  }
              return;
            }
          for (unsigned int e = 0; e <= remaining; ++e)
            {
              a[d] = e;
              self(self, d + 1, remaining - e);
            }
        };
        recurse(recurse, 0, degree);
        return result;
      }



      template <int dim>
      double
      monomial(const std::array<unsigned int, dim> &a, const Point<dim> &p)
      {
        double r = 1.;
        for (unsigned int d = 0; d < dim; ++d)
          for (unsigned int e = 0; e < a[d]; ++e)
            r *= p[d];
        return r;
      }



      /**
       * Candidate test functions spanning the Nedelec space of the first kind
       * of degree @p degree - 1, N_{k-1} = P_{k-2}^d + S_{k-1}, with the
       * homogeneous polynomials S_{k-1} of degree k-1 orthogonal to x,
       * spanned by x^perp m in 2d and x x (m e_c) in 3d for homogeneous m of
       * degree k-2. The 3d candidates are linearly dependent.
       */
      template <int dim>
      std::vector<Tensor<1, dim>>
      nedelec_candidates(const unsigned int degree, const Point<dim> &p)
      {
        std::vector<Tensor<1, dim>> result;
        const int                   k = degree;
        for (const auto &a : monomial_exponents<dim>(k - 2, false))
          for (unsigned int c = 0; c < dim; ++c)
            {
              Tensor<1, dim> q;
              q[c] = monomial<dim>(a, p);
              result.push_back(q);
            }
        for (const auto &a : monomial_exponents<dim>(k - 2, true))
          {
            const double m = monomial<dim>(a, p);
            if constexpr (dim == 2)
              {
                Tensor<1, dim> q;
                q[0] = -p[1] * m;
                q[1] = p[0] * m;
                result.push_back(q);
              }
            else if constexpr (dim == 3)
              for (unsigned int c = 0; c < dim; ++c)
                {
                  Tensor<1, dim> e;
                  e[c] = m;
                  result.push_back(cross_product_3d(Tensor<1, dim>(p), e));
                }
          }
        return result;
      }
    } // namespace
  } // namespace FE_SimplexBDM
} // namespace internal



template <int dim, int spacedim>
FE_SimplexBDM<dim, spacedim>::FE_SimplexBDM(const unsigned int degree)
  : FE_PolyTensor<dim, spacedim>(
      internal::FE_SimplexBDM::Polynomials<dim>(degree),
      FiniteElementData<dim>(internal::FE_SimplexBDM::get_dpo_vector(dim,
                                                                     degree),
                             ReferenceCells::get_simplex<dim>(),
                             dim,
                             degree,
                             FiniteElementData<dim>::Hdiv),
      internal::FE_SimplexBDM::get_ria_vector(dim, degree),
      std::vector<ComponentMask>(
        internal::FE_SimplexBDM::Polynomials<dim>(degree).n(),
        ComponentMask(std::vector<bool>(dim, true))))
{
  Assert(dim >= 2, ExcImpossibleInDim(dim));
  Assert(degree >= 1, ExcMessage("The lowest-order BDM element has degree 1."));

  this->mapping_kind = {mapping_raviart_thomas};

  const ReferenceCell<dim> reference_cell = this->reference_cell();
  const unsigned int       n_faces        = reference_cell.n_faces();

  // Face lattice points of degree k in the coordinates of the reference face,
  // ordered like the face support points of FE_SimplexP: in 3d, the point
  // with barycentric coordinates (k-i-j, i, j)/k has index
  // i + j (k+1) - j (j-1)/2.
  std::vector<Point<dim - 1>> face_points;
  if (dim == 2)
    for (unsigned int i = 0; i <= degree; ++i)
      {
        Point<dim - 1> p;
        p[0] = static_cast<double>(i) / degree;
        face_points.push_back(p);
      }
  else
    for (unsigned int j = 0; j <= degree; ++j)
      for (unsigned int i = 0; i <= degree - j; ++i)
        {
          Point<dim - 1> p;
          p[0] = static_cast<double>(i) / degree;
          if (dim > 2)
            p[dim - 2] = static_cast<double>(j) / degree;
          face_points.push_back(p);
        }
  n_face_points = face_points.size();
  AssertDimension(n_face_points, this->n_dofs_per_face(0));
  this->generalized_face_support_points[0] = face_points;

  // Generalized support points on the faces of the reference cell, and the
  // outward face normals scaled with the ratio of the face area to the area
  // of the reference face (the reference line has length 1, the reference
  // triangle area 1/2).
  scaled_face_normals.resize(n_faces);
  for (unsigned int f = 0; f < n_faces; ++f)
    {
      std::array<Point<dim>, dim> v;
      for (unsigned int i = 0; i < dim; ++i)
        v[i] = reference_cell.vertex(reference_cell.face_to_cell_vertices(
          f, i, numbers::default_geometric_orientation));

      Tensor<1, dim> normal;
      if constexpr (dim == 2)
        normal = cross_product_2d(v[1] - v[0]);
      else if constexpr (dim == 3)
        normal = cross_product_3d(v[1] - v[0], v[2] - v[0]);
      if (normal * reference_cell.face_normal_vector(f) < 0)
        normal *= -1.;
      scaled_face_normals[f] = normal;

      for (const auto &fp : face_points)
        {
          // affine map of the reference face to face f
          Point<dim> p = v[0];
          for (unsigned int d = 0; d < dim - 1; ++d)
            p += fp[d] * (v[d + 1] - v[0]);
          this->generalized_support_points.push_back(p);
        }
    }

  // Interior moments against the Nedelec space of the first kind of degree
  // k-1: orthonormalize the candidates in L2 on the reference cell, dropping
  // the linearly dependent ones, and select a maximal set of them that is
  // linearly independent of the face functionals, measured on the polynomial
  // space.
  if (this->n_dofs_per_cell() > n_faces * n_face_points)
    {
      const QGaussSimplex<dim> quadrature(degree + 1);
      const unsigned int       n_q = quadrature.size();

      const unsigned int n_dofs = this->n_dofs_per_cell();
      // all functionals as rows on the raw polynomial basis
      std::vector<Vector<double>> rows;
      {
        std::vector<Tensor<1, dim>> values(n_dofs);
        std::vector<Tensor<2, dim>> g;
        std::vector<Tensor<3, dim>> gg;
        std::vector<Tensor<4, dim>> t3;
        std::vector<Tensor<5, dim>> t4;
        for (unsigned int f = 0; f < n_faces; ++f)
          for (unsigned int i = 0; i < n_face_points; ++i)
            {
              this->poly_space->evaluate(
                this->generalized_support_points[f * n_face_points + i],
                values,
                g,
                gg,
                t3,
                t4);
              Vector<double> row(n_dofs);
              for (unsigned int j = 0; j < n_dofs; ++j)
                row[j] = values[j] * scaled_face_normals[f];
              rows.push_back(row);
            }

        std::vector<std::vector<Tensor<1, dim>>> poly_values(n_q);
        std::vector<std::vector<Tensor<1, dim>>> candidates(n_q);
        for (unsigned int q = 0; q < n_q; ++q)
          {
            this->poly_space->evaluate(
              quadrature.point(q), values, g, gg, t3, t4);
            poly_values[q] = values;
            candidates[q]  = internal::FE_SimplexBDM::nedelec_candidates<dim>(
              degree, quadrature.point(q));
          }

        // orthonormalized copy of the accepted rows for the selection
        std::vector<Vector<double>> basis;
        const auto add_if_independent = [&](const Vector<double> &row) {
          Vector<double> r(row);
          for (unsigned int pass = 0; pass < 2; ++pass)
            for (const auto &b : basis)
              r.add(-(r * b), b);
          if (r.l2_norm() > 1e-8 * row.l2_norm())
            {
              r /= r.l2_norm();
              basis.push_back(r);
              return true;
            }
          return false;
        };
        for (const auto &row : rows)
          {
            const bool independent = add_if_independent(row);
            Assert(independent, ExcInternalError());
            (void)independent;
          }

        // Gram-Schmidt in the L2 inner product evaluated by the quadrature,
        // twice for stability; the coefficients refer to the candidates
        const unsigned int n_candidates = candidates[0].size();
        std::vector<std::vector<Tensor<1, dim>>> ortho_values;
        std::vector<std::vector<double>>         ortho_coefficients;
        const auto inner = [&](const std::vector<Tensor<1, dim>> &a,
                               const std::vector<Tensor<1, dim>> &b) {
          double r = 0.;
          for (unsigned int q = 0; q < n_q; ++q)
            r += quadrature.weight(q) * (a[q] * b[q]);
          return r;
        };
        for (unsigned int m = 0; m < n_candidates; ++m)
          {
            std::vector<Tensor<1, dim>> v(n_q);
            for (unsigned int q = 0; q < n_q; ++q)
              v[q] = candidates[q][m];
            std::vector<double> c(n_candidates, 0.);
            c[m]                     = 1.;
            const double norm_before = std::sqrt(inner(v, v));
            for (unsigned int pass = 0; pass < 2; ++pass)
              for (unsigned int o = 0; o < ortho_values.size(); ++o)
                {
                  const double a = inner(v, ortho_values[o]);
                  for (unsigned int q = 0; q < n_q; ++q)
                    v[q] -= a * ortho_values[o][q];
                  for (unsigned int j = 0; j < n_candidates; ++j)
                    c[j] -= a * ortho_coefficients[o][j];
                }
            const double norm = std::sqrt(inner(v, v));
            if (norm > 1e-10 * norm_before)
              {
                for (unsigned int q = 0; q < n_q; ++q)
                  v[q] /= norm;
                for (unsigned int j = 0; j < n_candidates; ++j)
                  c[j] /= norm;
                ortho_values.push_back(std::move(v));
                ortho_coefficients.push_back(std::move(c));
              }
          }

        for (unsigned int m = 0; m < ortho_values.size(); ++m)
          {
            Vector<double> row(n_dofs);
            for (unsigned int q = 0; q < n_q; ++q)
              for (unsigned int j = 0; j < n_dofs; ++j)
                row[j] += quadrature.weight(q) *
                          (poly_values[q][j] * ortho_values[m][q]);
            if (row.l2_norm() > 1e-12 && add_if_independent(row))
              {
                interior_test_functions.push_back(ortho_values[m]);
                interior_test_function_coefficients.push_back(
                  ortho_coefficients[m]);
              }
          }
      }
      AssertDimension(interior_test_functions.size(),
                      this->n_dofs_per_cell() - n_faces * n_face_points);

      for (unsigned int q = 0; q < n_q; ++q)
        {
          this->generalized_support_points.push_back(quadrature.point(q));
          interior_weights.push_back(quadrature.weight(q));
        }
    }

  // Generate the shape functions as the dual basis of the degrees of freedom.
  const FullMatrix<double> M = FETools::compute_node_matrix(*this);
  this->inverse_node_matrix.reinit(this->n_dofs_per_cell(),
                                   this->n_dofs_per_cell());
  this->inverse_node_matrix.invert(M);

  // Permutation of the face degrees of freedom for faces seen in a
  // non-standard orientation: in 2d, the points on a line are reversed, in
  // 3d, the lattice points are permuted like the vertices of the face. In
  // both cases, the sign changes for orientations that are reflections.
  if (dim == 2)
    {
      for (unsigned int i = 0; i < this->n_dofs_per_line(); ++i)
        this->adjust_line_dof_index_for_line_orientation_table[i] =
          this->n_dofs_per_line() - 1 - i - i;
    }
  else if (dim == 3)
    {
      const unsigned int face_no = 0;
      const auto         face_reference_cell =
        reference_cell.face_reference_cell(face_no);
      const unsigned int r = degree;
      for (unsigned int j = 0, dof_index = 0; j <= r; ++j)
        for (unsigned int i = 0; i <= r - j; ++i, ++dof_index)
          {
            const std::array<unsigned int, 3> local_indices{{r - i - j, i, j}};
            for (types::geometric_orientation orientation = 0;
                 orientation < reference_cell.n_face_orientations(face_no);
                 ++orientation)
              {
                const auto permuted_indices =
                  face_reference_cell.permute_by_combined_orientation(
                    make_array_view(local_indices),
                    face_reference_cell.get_inverse_combined_orientation(
                      orientation));
                const unsigned int k =
                  permuted_indices[1] + permuted_indices[2] * (r + 1) -
                  (permuted_indices[2] * (permuted_indices[2] - 1)) / 2;
                this->adjust_quad_dof_index_for_face_orientation_table[face_no](
                  dof_index, orientation) =
                  static_cast<int>(k) - static_cast<int>(dof_index);
                // odd permutations of the face vertices reverse the normal
                this->adjust_quad_dof_sign_for_face_orientation_table[face_no](
                  dof_index, orientation) = (orientation % 2 == 1);
              }
          }
    }
}



template <int dim, int spacedim>
std::string
FE_SimplexBDM<dim, spacedim>::get_name() const
{
  std::ostringstream namebuf;
  namebuf << "FE_SimplexBDM<" << Utilities::dim_string(dim, spacedim) << ">("
          << this->degree << ")";
  return namebuf.str();
}



template <int dim, int spacedim>
std::unique_ptr<FiniteElement<dim, spacedim>>
FE_SimplexBDM<dim, spacedim>::clone() const
{
  return std::make_unique<FE_SimplexBDM<dim, spacedim>>(*this);
}



template <int dim, int spacedim>
void
FE_SimplexBDM<dim, spacedim>::
  convert_generalized_support_point_values_to_dof_values(
    const std::vector<Vector<double>> &support_point_values,
    std::vector<double>               &nodal_values) const
{
  AssertDimension(support_point_values.size(),
                  this->generalized_support_points.size());
  AssertDimension(nodal_values.size(), this->n_dofs_per_cell());

  const unsigned int n_faces = this->reference_cell().n_faces();
  unsigned int       dof     = 0;
  unsigned int       point   = 0;
  for (unsigned int f = 0; f < n_faces; ++f)
    for (unsigned int i = 0; i < n_face_points; ++i, ++dof, ++point)
      {
        double v = 0.;
        for (unsigned int d = 0; d < dim; ++d)
          v += support_point_values[point](d) * scaled_face_normals[f][d];
        nodal_values[dof] = v;
      }

  for (const auto &test : interior_test_functions)
    {
      double v = 0.;
      for (unsigned int q = 0; q < interior_weights.size(); ++q)
        for (unsigned int d = 0; d < dim; ++d)
          v += interior_weights[q] * support_point_values[point + q](d) *
               test[q][d];
      nodal_values[dof++] = v;
    }
  AssertDimension(dof, this->n_dofs_per_cell());
}



template <int dim, int spacedim>
unsigned int
FE_SimplexBDM<dim, spacedim>::face_to_cell_index(
  const unsigned int                 face_dof_index,
  const unsigned int                 face,
  const types::geometric_orientation combined_orientation) const
{
  return FETools::face_to_cell_index(*this,
                                     face_dof_index,
                                     face,
                                     combined_orientation);
}



template <int dim, int spacedim>
FiniteElementDomination::Domination
FE_SimplexBDM<dim, spacedim>::compare_for_domination(
  const FiniteElement<dim, spacedim> &fe_other,
  const unsigned int                  codim) const
{
  Assert(codim <= dim, ExcImpossibleInDim(dim));
  (void)codim;

  if (const auto *fe_bdm_other =
        dynamic_cast<const FE_SimplexBDM<dim, spacedim> *>(&fe_other))
    {
      if (this->degree < fe_bdm_other->degree)
        return FiniteElementDomination::this_element_dominates;
      else if (this->degree == fe_bdm_other->degree)
        return FiniteElementDomination::either_element_can_dominate;
      else
        return FiniteElementDomination::other_element_dominates;
    }
  else if (const auto *fe_nothing =
             dynamic_cast<const FE_Nothing<dim, spacedim> *>(&fe_other))
    {
      if (fe_nothing->is_dominating())
        return FiniteElementDomination::other_element_dominates;
      else
        return FiniteElementDomination::no_requirements;
    }

  DEAL_II_NOT_IMPLEMENTED();
  return FiniteElementDomination::neither_element_dominates;
}



template <int dim, int spacedim>
const FullMatrix<double> &
FE_SimplexBDM<dim, spacedim>::get_prolongation_matrix(
  const unsigned int         child,
  const RefinementCase<dim> &refinement_case) const
{
  if (dim == 3)
    Assert(RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_68)) ||
             RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_57)) ||
             RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_49)),
           ExcNotImplemented());
  else
    Assert(refinement_case ==
             RefinementCase<dim>(RefinementCase<dim>::isotropic_refinement),
           ExcNotImplemented());
  AssertDimension(dim, spacedim);

  // initialization upon first request
  if (this->prolongation[refinement_case - 1][child].n() == 0)
    {
      std::scoped_lock lock(prolongation_matrix_mutex);

      // if matrix got updated while waiting for the lock
      if (this->prolongation[refinement_case - 1][child].n() ==
          this->n_dofs_per_cell())
        return this->prolongation[refinement_case - 1][child];

      auto &this_nonconst = const_cast<FE_SimplexBDM<dim, spacedim> &>(*this);

      // The embedding is computed without the sign changes of the faces of
      // the children within the refined reference cell: the parent shape
      // functions are pulled back to the reference cell of each child with
      // the contravariant Piola transformation, u_child(x) = det(A) A^{-1}
      // u(A x + b), and the degrees of freedom of the child are applied.
      const ReferenceCell<dim> reference_cell = this->reference_cell();
      const unsigned int       n              = this->n_dofs_per_cell();
      const unsigned int       first =
        (dim == 3) ?
          static_cast<unsigned int>(IsotropicRefinementChoice::cut_tet_68) :
          static_cast<unsigned int>(RefinementCase<dim>::isotropic_refinement);
      const unsigned int last =
        (dim == 3) ?
          static_cast<unsigned int>(IsotropicRefinementChoice::cut_tet_49) :
          static_cast<unsigned int>(RefinementCase<dim>::isotropic_refinement);
      for (unsigned int ref_case = first; ref_case <= last; ++ref_case)
        {
          Triangulation<dim> tria;
          GridGenerator::reference_cell(tria, reference_cell);
          tria.begin_active()->set_refine_flag(
            RefinementCase<dim>::isotropic_refinement);
          if (dim == 3)
            tria.begin_active()->set_refine_choice(ref_case);
          tria.execute_coarsening_and_refinement();

          std::vector<FullMatrix<double>> matrices;
          for (const auto &child_cell : tria.begin(0)->child_iterators())
            {
              Tensor<2, dim> A;
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  A[e][d] =
                    child_cell->vertex(d + 1)[e] - child_cell->vertex(0)[e];
              const Point<dim>     b     = child_cell->vertex(0);
              const Tensor<2, dim> piola = determinant(A) * invert(A);

              FullMatrix<double>          P(n, n);
              std::vector<Vector<double>> values(
                this->generalized_support_points.size(), Vector<double>(dim));
              std::vector<double> dof_values(n);
              for (unsigned int j = 0; j < n; ++j)
                {
                  for (unsigned int q = 0;
                       q < this->generalized_support_points.size();
                       ++q)
                    {
                      const Point<dim> x =
                        Point<dim>(A * this->generalized_support_points[q]) + b;
                      Tensor<1, dim> u;
                      for (unsigned int c = 0; c < dim; ++c)
                        u[c] = this->shape_value_component(j, x, c);
                      const Tensor<1, dim> u_child = piola * u;
                      for (unsigned int c = 0; c < dim; ++c)
                        values[q](c) = u_child[c];
                    }
                  this->convert_generalized_support_point_values_to_dof_values(
                    values, dof_values);
                  for (unsigned int i = 0; i < n; ++i)
                    P(i, j) =
                      std::abs(dof_values[i]) > 1e-12 ? dof_values[i] : 0.;
                }
              matrices.push_back(std::move(P));
            }
          this_nonconst.prolongation[ref_case - 1] = std::move(matrices);
        }
    }

  return this->prolongation[refinement_case - 1][child];
}



template <int dim, int spacedim>
const FullMatrix<double> &
FE_SimplexBDM<dim, spacedim>::get_restriction_matrix(
  const unsigned int         child,
  const RefinementCase<dim> &refinement_case) const
{
  if (dim == 3)
    Assert(RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_68)) ||
             RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_57)) ||
             RefinementCase<dim>(refinement_case) ==
               RefinementCase<dim>(
                 static_cast<char>(IsotropicRefinementChoice::cut_tet_49)),
           ExcNotImplemented());
  else
    Assert(refinement_case ==
             RefinementCase<dim>(RefinementCase<dim>::isotropic_refinement),
           ExcNotImplemented());
  AssertDimension(dim, spacedim);

  // initialization upon first request
  if (this->restriction[refinement_case - 1][child].n() == 0)
    {
      std::scoped_lock lock(restriction_matrix_mutex);

      // if matrix got updated while waiting for the lock
      if (this->restriction[refinement_case - 1][child].n() ==
          this->n_dofs_per_cell())
        return this->restriction[refinement_case - 1][child];

      auto &this_nonconst = const_cast<FE_SimplexBDM<dim, spacedim> &>(*this);

      // The degrees of freedom of the parent are applied to the function
      // that is given on each child by the contravariant Piola transform of
      // a child shape function, u(x) = det(A)^{-1} A u_child(A^{-1}(x - b)),
      // i.e., the inverse of the transformation of the prolongation. A
      // point value of the normal component on a face of the parent is taken
      // from the first child that contains the point; the interior moments
      // are integrated exactly on each child.
      const ReferenceCell<dim> reference_cell = this->reference_cell();
      const unsigned int       n              = this->n_dofs_per_cell();
      const unsigned int       n_faces        = reference_cell.n_faces();
      const unsigned int       n_face_dofs    = n_faces * n_face_points;
      const QGaussSimplex<dim> quadrature(this->degree + 1);

      const unsigned int first =
        (dim == 3) ?
          static_cast<unsigned int>(IsotropicRefinementChoice::cut_tet_68) :
          static_cast<unsigned int>(RefinementCase<dim>::isotropic_refinement);
      const unsigned int last =
        (dim == 3) ?
          static_cast<unsigned int>(IsotropicRefinementChoice::cut_tet_49) :
          static_cast<unsigned int>(RefinementCase<dim>::isotropic_refinement);
      for (unsigned int ref_case = first; ref_case <= last; ++ref_case)
        {
          Triangulation<dim> tria;
          GridGenerator::reference_cell(tria, reference_cell);
          tria.begin_active()->set_refine_flag(
            RefinementCase<dim>::isotropic_refinement);
          if (dim == 3)
            tria.begin_active()->set_refine_choice(ref_case);
          tria.execute_coarsening_and_refinement();

          std::vector<bool>               face_dof_is_set(n_face_dofs, false);
          std::vector<FullMatrix<double>> matrices;
          for (const auto &child_cell : tria.begin(0)->child_iterators())
            {
              Tensor<2, dim> A;
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  A[e][d] =
                    child_cell->vertex(d + 1)[e] - child_cell->vertex(0)[e];
              const Point<dim>     b       = child_cell->vertex(0);
              const Tensor<2, dim> A_inv   = invert(A);
              const double         det_A   = determinant(A);
              const auto           u_child = [&](const unsigned int j,
                                                 const Point<dim>  &x_child) {
                Tensor<1, dim> u;
                for (unsigned int c = 0; c < dim; ++c)
                  u[c] = this->shape_value_component(j, x_child, c);
                return Tensor<1, dim>(A * u / det_A);
              };

              FullMatrix<double> R(n, n);

              // point values of the normal component on the faces
              for (unsigned int i = 0; i < n_face_dofs; ++i)
                {
                  if (face_dof_is_set[i])
                    continue;
                  const Point<dim> x_child(
                    A_inv * (this->generalized_support_points[i] - b));
                  if (reference_cell.contains_point(x_child, 1e-12) == false)
                    continue;
                  face_dof_is_set[i] = true;
                  for (unsigned int j = 0; j < n; ++j)
                    R(i, j) = u_child(j, x_child) *
                              scaled_face_normals[i / n_face_points];
                }

              // interior moments, integrated on the child with the
              // transformation x = A x_child + b, dx = |det(A)| dx_child
              for (unsigned int q = 0; q < quadrature.size(); ++q)
                {
                  const Point<dim> x = Point<dim>(A * quadrature.point(q)) + b;
                  const std::vector<Tensor<1, dim>> candidates =
                    internal::FE_SimplexBDM::nedelec_candidates<dim>(
                      this->degree, x);
                  const double JxW = quadrature.weight(q) * std::abs(det_A);
                  for (unsigned int m = 0;
                       m < interior_test_function_coefficients.size();
                       ++m)
                    {
                      Tensor<1, dim> test;
                      for (unsigned int c = 0; c < candidates.size(); ++c)
                        test += interior_test_function_coefficients[m][c] *
                                candidates[c];
                      for (unsigned int j = 0; j < n; ++j)
                        R(n_face_dofs + m, j) +=
                          (u_child(j, quadrature.point(q)) * test) * JxW;
                    }
                }

              for (unsigned int i = 0; i < n; ++i)
                for (unsigned int j = 0; j < n; ++j)
                  if (std::abs(R(i, j)) < 1e-12)
                    R(i, j) = 0.;
              matrices.push_back(std::move(R));
            }
          Assert(std::all_of(face_dof_is_set.begin(),
                             face_dof_is_set.end(),
                             [](const bool b) { return b; }),
                 ExcInternalError());
          this_nonconst.restriction[ref_case - 1] = std::move(matrices);
        }
    }

  return this->restriction[refinement_case - 1][child];
}



// explicit instantiations
#include "fe/fe_simplex_bdm.inst"

DEAL_II_NAMESPACE_CLOSE
