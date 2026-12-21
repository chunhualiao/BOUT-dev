#include "gtest/gtest.h"

#include "test_extras.hxx"

#include "bout/constants.hxx"
#include "bout/derivs.hxx"
#include "bout/difops.hxx"
#include "bout/index_derivs_interface.hxx"
#include "bout/stencil_expr.hxx"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>

#include "fake_mesh.hxx"
#include "fake_mesh_fixture.hxx"

namespace {

Field3D makeTestField(Mesh* mesh, CELL_LOC location) {
  Field3D result(mesh, location);
  result.allocate();

  for (auto i : result.getRegion("RGN_ALL")) {
    const BoutReal x = i.x();
    const BoutReal z = i.z();
    result[i] = (x * x * x + 2.0 * i.y() + z * z * z + x * z) / 256.0;
  }

  return result;
}

void fillTestField(Field3D& result, BoutReal offset = 0.0) {
  for (auto i : result.getRegion("RGN_ALL")) {
    result[i] = offset + 0.1 * i.x() + 0.2 * i.y() + 0.3 * i.z() + 0.05 * i.x() * i.z();
  }
}

Field3DParallel makeParallelTestField(Mesh* mesh, CELL_LOC location) {
  Field3DParallel result(mesh, location);
  result.allocate();
  fillTestField(result);
  result.splitParallelSlices();

  for (size_t slice = 0; slice < result.numberParallelSlices(); ++slice) {
    result.yup(slice).allocate();
    result.ydown(slice).allocate();
    // Distinguish the two sides and each slice from the central field.
    const BoutReal offset = 0.125 * (slice + 1) * (slice + 1);
    fillTestField(result.yup(slice), offset);
    fillTestField(result.ydown(slice), -offset);
  }

  return result;
}

Field3D expectedDDX(const Field3D& input, CELL_LOC outloc, const std::string& method,
                    const std::string& region = "RGN_NOBNDRY") {
  const auto resolved_outloc = (outloc == CELL_DEFAULT) ? input.getLocation() : outloc;
  const auto* coords = input.getCoordinates(resolved_outloc);
  auto dx = Field3D{coords->dx()}.setLocation(resolved_outloc);
  Field3D result = bout::derivatives::index::DDX(input, resolved_outloc, method, region);
  result /= dx;

  if (input.getMesh()->IncIntShear) {
    auto dz = Field3D{coords->dz()}.setLocation(resolved_outloc);
    auto torsion = Field3D{coords->IntShiftTorsion()}.setLocation(resolved_outloc);
    auto torsion_term =
        bout::derivatives::index::DDZ(input, resolved_outloc, method, region);
    torsion_term /= dz;
    torsion_term *= torsion;
    result += torsion_term;
  }

  return result;
}

class DDXDispatchExprTest : public FakeMeshFixture_tmpl<7, 5, 7> {
public:
  DDXDispatchExprTest() {
    for (auto* current_mesh : {bout::globals::mesh, mesh_staggered}) {
      current_mesh->xstart = 2;
      current_mesh->xend = current_mesh->LocalNx - 3;
      current_mesh->addRegion3D(x_safe_region, Region<Ind3D>(2, current_mesh->LocalNx - 3,
                                                             0, current_mesh->LocalNy - 1,
                                                             0, current_mesh->LocalNz - 1,
                                                             current_mesh->LocalNy,
                                                             current_mesh->LocalNz));
    }
  }

  static constexpr auto x_safe_region = "RGN_XSAFE";
};

class DDXDispatchExprParamTest
    : public DDXDispatchExprTest,
      public ::testing::WithParamInterface<std::tuple<CELL_LOC, CELL_LOC, DIFF_METHOD>> {
};

class DDXDispatchExprMethodTest : public DDXDispatchExprTest,
                                  public ::testing::WithParamInterface<DIFF_METHOD> {};

class DDZDispatchExprTest : public FakeMeshFixture {};

class DDZDispatchExprParamTest
    : public DDZDispatchExprTest,
      public ::testing::WithParamInterface<std::tuple<CELL_LOC, CELL_LOC, DIFF_METHOD>> {
};

class DDYDispatchExprTest : public FakeMeshFixture {};

class DDYDispatchExprTwoSliceTest : public FakeMeshFixture_tmpl<5, 7, 7> {
public:
  DDYDispatchExprTwoSliceTest() {
    for (auto* current_mesh : {bout::globals::mesh, mesh_staggered}) {
      current_mesh->ystart = 2;
      current_mesh->yend = current_mesh->LocalNy - 3;
      current_mesh->addRegion3D(y_safe_region, Region<Ind3D>(0, current_mesh->LocalNx - 1,
                                                             2, current_mesh->LocalNy - 3,
                                                             0, current_mesh->LocalNz - 1,
                                                             current_mesh->LocalNy,
                                                             current_mesh->LocalNz));
    }
  }

  static constexpr auto y_safe_region = "RGN_YSAFE";
};

std::string paramToString(
    const ::testing::TestParamInfo<std::tuple<CELL_LOC, CELL_LOC, DIFF_METHOD>>& param) {
  const auto [inloc, outloc, method] = param.param;
  return toString(inloc) + "_to_" + toString(outloc) + "_" + toString(method);
}

std::string methodToString(const ::testing::TestParamInfo<DIFF_METHOD>& param) {
  return toString(param.param);
}

} // namespace

INSTANTIATE_TEST_SUITE_P(
    SupportedLocations, DDXDispatchExprParamTest,
    ::testing::Values(std::make_tuple(CELL_CENTRE, CELL_CENTRE, DIFF_C2),
                      std::make_tuple(CELL_CENTRE, CELL_CENTRE, DIFF_C4),
                      std::make_tuple(CELL_CENTRE, CELL_XLOW, DIFF_C2),
                      std::make_tuple(CELL_CENTRE, CELL_XLOW, DIFF_C4),
                      std::make_tuple(CELL_XLOW, CELL_CENTRE, DIFF_C2),
                      std::make_tuple(CELL_XLOW, CELL_CENTRE, DIFF_C4),
                      std::make_tuple(CELL_XLOW, CELL_XLOW, DIFF_C2),
                      std::make_tuple(CELL_XLOW, CELL_XLOW, DIFF_C4)),
    paramToString);

INSTANTIATE_TEST_SUITE_P(SupportedMethods, DDXDispatchExprMethodTest,
                         ::testing::Values(DIFF_W2, DIFF_W3, DIFF_S2), methodToString);

INSTANTIATE_TEST_SUITE_P(
    SupportedLocations, DDZDispatchExprParamTest,
    ::testing::Values(std::make_tuple(CELL_CENTRE, CELL_CENTRE, DIFF_C2),
                      std::make_tuple(CELL_CENTRE, CELL_CENTRE, DIFF_C4),
                      std::make_tuple(CELL_CENTRE, CELL_ZLOW, DIFF_C2),
                      std::make_tuple(CELL_CENTRE, CELL_ZLOW, DIFF_C4),
                      std::make_tuple(CELL_ZLOW, CELL_CENTRE, DIFF_C2),
                      std::make_tuple(CELL_ZLOW, CELL_CENTRE, DIFF_C4),
                      std::make_tuple(CELL_ZLOW, CELL_ZLOW, DIFF_C2),
                      std::make_tuple(CELL_ZLOW, CELL_ZLOW, DIFF_C4)),
    paramToString);

TEST_P(DDXDispatchExprParamTest, MatchesDDX) {
  const auto [inloc, outloc, method] = GetParam();
  auto input = makeTestField(mesh_staggered, inloc);

  const auto actual =
      Field3D{DDX(input, outloc, method, DDXDispatchExprTest::x_safe_region)};
  const auto expected =
      expectedDDX(input, outloc, toString(method), DDXDispatchExprTest::x_safe_region);

  EXPECT_EQ(actual.getLocation(), outloc);
  EXPECT_TRUE(IsFieldEqual(actual, expected, DDXDispatchExprTest::x_safe_region));
}

TEST_P(DDXDispatchExprMethodTest, MatchesDDX) {
  Field3D input(mesh_staggered, CELL_CENTRE);
  input.allocate();
  // Nonzero fourth difference with negative, zero and positive centres for S2.
  for (auto i : input.getRegion("RGN_ALL")) {
    const BoutReal x = i.x() - 3.0;
    input[i] = (x * x * x * x + 16.0 * x) / 256.0;
  }

  const auto actual =
      Field3D{DDX(input, CELL_CENTRE, GetParam(), DDXDispatchExprTest::x_safe_region)};
  const auto expected = expectedDDX(input, CELL_CENTRE, toString(GetParam()),
                                    DDXDispatchExprTest::x_safe_region);

  EXPECT_EQ(actual.getLocation(), CELL_CENTRE);
  ASSERT_TRUE(finite(actual, DDXDispatchExprTest::x_safe_region));
  EXPECT_TRUE(IsFieldEqual(actual, expected, DDXDispatchExprTest::x_safe_region));
}

TEST_P(DDZDispatchExprParamTest, MatchesDDZ) {
  const auto [inloc, outloc, method] = GetParam();
  auto input = makeTestField(mesh_staggered, inloc);

  const auto actual = Field3D{DDZ_stencil(input, outloc, method)};
  const auto expected = DDZ(input, outloc, toString(method));

  EXPECT_EQ(actual.getLocation(), outloc);
  EXPECT_TRUE(IsFieldEqual(actual, expected, "RGN_NOBNDRY"));
}

TEST_F(DDXDispatchExprTest, UsesRequestedRegion) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  const auto actual = Field3D{DDX(input, CELL_XLOW, DIFF_C2, x_safe_region)};
  const auto expected = expectedDDX(input, CELL_XLOW, "C2", x_safe_region);

  EXPECT_EQ(actual.getLocation(), CELL_XLOW);
  EXPECT_TRUE(IsFieldEqual(actual, expected, x_safe_region));
}

TEST_F(DDXDispatchExprTest, RejectsUnsupportedMethods) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDX(input, CELL_DEFAULT, "unknown"), BoutException);
  EXPECT_THROW((void)DDX(input, CELL_DEFAULT, DIFF_U1), BoutException);
  EXPECT_THROW((void)DDX(input, CELL_XLOW, DIFF_W3), BoutException);
}

using DDXDispatchExprOneGuardTest = FakeMeshFixture;

TEST_F(DDXDispatchExprOneGuardTest, RejectsInsufficientGuards) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);
  ASSERT_EQ(mesh_staggered->getNguard(DIRECTION::X), 1);
  EXPECT_NO_THROW((void)DDX(input, CELL_CENTRE, DIFF_C2));
  EXPECT_THROW((void)DDX(input, CELL_CENTRE, DIFF_C4), BoutException);
}

TEST_F(DDXDispatchExprTest, RejectsUnsupportedShearMethods) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  mesh_staggered->IncIntShear = true;

  EXPECT_THROW((void)DDX(input, CELL_DEFAULT, DIFF_W2), BoutException);
}

TEST_F(DDXDispatchExprTest, ResolvesCentredDefaultMethodFromMesh) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  Options diff_options{{"ddx", {{"first", "C4"}}}, {"ddxstag", {{"first", "C2"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&diff_options);

  EXPECT_EQ(mesh_staggered->getDefaultMethod(DIRECTION::X, DERIV::Standard), DIFF_C4);
  const auto centre_actual =
      Field3D{DDX(input, CELL_CENTRE, DIFF_DEFAULT, x_safe_region)};
  const auto centre_expected = expectedDDX(input, CELL_CENTRE, "C4", x_safe_region);
  const auto c2 = expectedDDX(input, CELL_CENTRE, "C2", x_safe_region);
  ASSERT_FALSE(IsFieldEqual(c2, centre_expected, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(centre_actual, centre_expected, x_safe_region));
}

TEST_F(DDXDispatchExprTest, ResolvesStaggeredDefaultMethodFromMesh) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  Options diff_options{{"ddx", {{"first", "C4"}}}, {"ddxstag", {{"first", "C2"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&diff_options);

  EXPECT_EQ(mesh_staggered->getDefaultMethod(DIRECTION::X, DERIV::Standard, STAGGER::C2L),
            DIFF_C2);
  const auto staggered_actual =
      Field3D{DDX(input, CELL_XLOW, DIFF_DEFAULT, x_safe_region)};
  const auto staggered_expected = expectedDDX(input, CELL_XLOW, "C2", x_safe_region);
  const auto c4 = expectedDDX(input, CELL_XLOW, "C4", x_safe_region);
  ASSERT_FALSE(IsFieldEqual(c4, staggered_expected, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(staggered_actual, staggered_expected, x_safe_region));
}

TEST_F(DDXDispatchExprTest, IncludesIntegratedShearCorrection) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);
  mesh_staggered->IncIntShear = true;
  auto* coords = mesh_staggered->getCoordinates();

  // Populate the accessor before changing the coefficient, as a model may do.
  const Field3D before{DDX(input, CELL_CENTRE, DIFF_C2, x_safe_region)};
  coords->setIntShiftTorsion(bout::FieldMetric(0.125, mesh_staggered));
  const auto expected = expectedDDX(input, CELL_CENTRE, "C2", x_safe_region);
  ASSERT_FALSE(IsFieldEqual(before, expected, x_safe_region));
  const Field3D actual{DDX(input, CELL_CENTRE, DIFF_C2, x_safe_region)};
  ASSERT_TRUE(finite(actual, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(actual, expected, x_safe_region));
}

TEST_F(DDXDispatchExprTest, ShearUsesIndependentDefaultsAndExplicitOverrides) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);
  mesh_staggered->IncIntShear = true;
  mesh_staggered->getCoordinates()->setIntShiftTorsion(
      bout::FieldMetric(0.125, mesh_staggered));
  Options options{{"ddx", {{"first", "C2"}}}, {"ddz", {{"first", "C4"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&options);

  // The eager reference forwards DEFAULT to each direction independently.
  const auto expected = expectedDDX(input, CELL_CENTRE, "DEFAULT", x_safe_region);
  const auto c2 = expectedDDX(input, CELL_CENTRE, "C2", x_safe_region);
  const auto c4 = expectedDDX(input, CELL_CENTRE, "C4", x_safe_region);
  ASSERT_FALSE(IsFieldEqual(c2, expected, x_safe_region));
  ASSERT_FALSE(IsFieldEqual(c4, expected, x_safe_region));
  const Field3D actual{DDX(input, CELL_CENTRE, DIFF_DEFAULT, x_safe_region)};
  const Field3D explicit_c2{DDX(input, CELL_CENTRE, "C2", x_safe_region)};
  const Field3D explicit_c4{DDX(input, CELL_CENTRE, DIFF_C4, x_safe_region)};
  ASSERT_TRUE(finite(actual, x_safe_region));
  ASSERT_TRUE(finite(explicit_c2, x_safe_region));
  ASSERT_TRUE(finite(explicit_c4, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(actual, expected, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(explicit_c2, c2, x_safe_region));
  EXPECT_TRUE(IsFieldEqual(explicit_c4, c4, x_safe_region));
}

TEST_F(DDXDispatchExprTest, RejectsUnsupportedShearCorrection) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);
  Options options{{"ddz", {{"first", "FFT"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&options);
  EXPECT_NO_THROW((void)DDX(input));
  mesh_staggered->IncIntShear = true;
  EXPECT_THROW((void)DDX(input), BoutException);
  EXPECT_NO_THROW((void)DDX(input, CELL_CENTRE, DIFF_C2));
  EXPECT_THROW((void)DDX(input, CELL_XLOW, DIFF_C2), BoutException);
}

TEST_F(DDZDispatchExprTest, UsesRequestedRegion) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  const auto actual = Field3D{DDZ_stencil(input, CELL_ZLOW, DIFF_C2, "RGN_ALL")};
  const auto expected = DDZ(input, CELL_ZLOW, "C2", "RGN_ALL");

  EXPECT_EQ(actual.getLocation(), CELL_ZLOW);
  EXPECT_TRUE(IsFieldEqual(actual, expected, "RGN_ALL"));
}

TEST_F(DDZDispatchExprTest, RejectsUnsupportedMethods) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDZ_stencil(input, CELL_DEFAULT, DIFF_FFT), BoutException);
  EXPECT_THROW((void)DDZ_stencil(input, CELL_DEFAULT, "unknown"), BoutException);
}

TEST_F(DDZDispatchExprTest, ResolvesDefaultMethodFromMesh) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  Options diff_options{{"ddz", {{"first", "C4"}}}, {"ddzstag", {{"first", "C2"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&diff_options);

  const auto centre_actual = Field3D{DDZ_stencil(input, CELL_CENTRE, DIFF_DEFAULT)};
  const auto centre_expected = DDZ(input, CELL_CENTRE, "C4");
  const auto c2 = DDZ(input, CELL_CENTRE, "C2");
  ASSERT_FALSE(IsFieldEqual(c2, centre_expected, "RGN_NOBNDRY"));
  EXPECT_TRUE(IsFieldEqual(centre_actual, centre_expected, "RGN_NOBNDRY"));

  const auto staggered_actual = Field3D{DDZ_stencil(input, CELL_ZLOW, DIFF_DEFAULT)};
  const auto staggered_expected = DDZ(input, CELL_ZLOW, "C2");
  const auto c4 = DDZ(input, CELL_ZLOW, "C4");
  ASSERT_FALSE(IsFieldEqual(c4, staggered_expected, "RGN_NOBNDRY"));
  EXPECT_TRUE(IsFieldEqual(staggered_actual, staggered_expected, "RGN_NOBNDRY"));
}

TEST_F(DDYDispatchExprTest, MatchesDDYC2) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  const auto actual = Field3D{DDY_stencil(input, CELL_CENTRE, DIFF_C2)};
  const auto expected = DDY(input, CELL_CENTRE, "C2");

  EXPECT_EQ(actual.getLocation(), CELL_CENTRE);
  ASSERT_TRUE(finite(actual, "RGN_NOBNDRY"));
  EXPECT_TRUE(IsFieldEqual(actual, expected, "RGN_NOBNDRY"));
}

// Default calls must resolve to exactly one overload, including for vectors.
static_assert(requires(const Vector2D& v2, const Vector3D& v3) {
  DDZ(v2);
  DDZ(v2, CELL_CENTRE);
  DDZ(v3);
  DDZ(v3, CELL_CENTRE);
  DDZ(v2, CELL_CENTRE, "C2");
  DDZ(v3, CELL_CENTRE, "C2");
});

TEST_F(DDYDispatchExprTest, RejectsWithoutParallelSlices) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDY_stencil(input), BoutException);
  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE), BoutException);
  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, "C2"), BoutException);
  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C2), BoutException);
}

TEST_F(DDYDispatchExprTwoSliceTest, RequiresAllocatedSlicesForSelectedMethod) {
  auto input = makeTestField(mesh_staggered, CELL_CENTRE);
  input.splitParallelSlices();
  input.yup(0) = 1.0;
  input.ydown(0) = 2.0;
  EXPECT_NO_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C2, y_safe_region));
  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C4, y_safe_region),
               BoutException);
  input.yup(1) = 3.0;
  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C4, y_safe_region),
               BoutException);
  input.ydown(1) = 4.0;
  EXPECT_NO_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C4, y_safe_region));
}

TEST_F(DDYDispatchExprTest, RejectsUnsupportedMethods) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_W3), BoutException);
}

TEST_F(DDYDispatchExprTest, RejectsStaggeredOutputs) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDY_stencil(input, CELL_YLOW, DIFF_C2), BoutException);
}

TEST_F(DDYDispatchExprTest, RejectsC4WithOneSlicePair) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  EXPECT_THROW((void)DDY_stencil(input, CELL_CENTRE, DIFF_C4), BoutException);
}

TEST_F(DDYDispatchExprTest, ResolvesDefaultMethodFromMesh) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  Options diff_options{{"ddy", {{"first", "C2"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&diff_options);

  const Field3D& field = input;
  const auto actual = Field3D{DDY_stencil(input, CELL_CENTRE, DIFF_DEFAULT)};
  const auto implicit_method = Field3D{DDY_stencil(field)};
  const auto explicit_method = Field3D{DDY_stencil(field, CELL_CENTRE, "diff_c2")};
  const auto expected = DDY(input, CELL_CENTRE, "C2");
  EXPECT_TRUE(IsFieldEqual(implicit_method, expected, "RGN_NOBNDRY"));
  EXPECT_TRUE(IsFieldEqual(explicit_method, expected, "RGN_NOBNDRY"));
  EXPECT_TRUE(IsFieldEqual(actual, expected, "RGN_NOBNDRY"));
}

TEST_F(DDYDispatchExprTwoSliceTest, MatchesDDYC4WithTwoSlicePairs) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  const auto actual = Field3D{DDY_stencil(input, CELL_CENTRE, DIFF_C4, y_safe_region)};
  const auto expected = DDY(input, CELL_CENTRE, "C4", y_safe_region);
  const auto c2 = DDY(input, CELL_CENTRE, "C2", y_safe_region);
  ASSERT_FALSE(IsFieldEqual(c2, expected, y_safe_region));

  EXPECT_EQ(actual.getLocation(), CELL_CENTRE);
  ASSERT_TRUE(finite(actual, y_safe_region));
  EXPECT_TRUE(IsFieldEqual(actual, expected, y_safe_region));
}

TEST_F(DDYDispatchExprTwoSliceTest, ResolvesDefaultMethodFromMesh) {
  auto input = makeParallelTestField(mesh_staggered, CELL_CENTRE);

  Options diff_options{{"ddy", {{"first", "C4"}}}};
  static_cast<FakeMesh*>(mesh_staggered)->initDerivs(&diff_options);

  const auto actual =
      Field3D{DDY_stencil(input, CELL_CENTRE, DIFF_DEFAULT, y_safe_region)};
  const auto expected = DDY(input, CELL_CENTRE, "C4", y_safe_region);
  const auto c2 = DDY(input, CELL_CENTRE, "C2", y_safe_region);
  ASSERT_FALSE(IsFieldEqual(c2, expected, y_safe_region));
  EXPECT_TRUE(IsFieldEqual(actual, expected, y_safe_region));
}

namespace {
class StencilIntegrationTest : public FakeMeshFixture_tmpl<5, 5, 8> {
protected:
  template <typename Expr>
  void checkStencil(const std::string& name, const Expr& expr, const Field3D& expected) {
    SCOPED_TRACE(name);
    static_assert(!std::is_same_v<Expr, Field3D>);
    constexpr BoutReal sentinel = -17.0;
    Field3D actual{sentinel, expected.getMesh()};
    for (auto i : actual.getRegion("RGN_NOBNDRY")) {
      actual[i] = std::numeric_limits<BoutReal>::quiet_NaN();
    }
    actual = expr;
    EXPECT_EQ(actual.getLocation(), expected.getLocation());
    EXPECT_EQ(actual.getRegionID(), actual.getMesh()->getRegionID("RGN_NOBNDRY"));
    BoutReal max_error = 0.0;
    BoutReal error2 = 0.0;
    BoutReal reference2 = 0.0;
    for (auto i : actual.getRegion("RGN_NOBNDRY")) {
      ASSERT_TRUE(std::isfinite(actual[i])) << i.ind;
      ASSERT_TRUE(std::isfinite(expected[i])) << i.ind;
      const auto delta = actual[i] - expected[i];
      max_error = std::max(max_error, std::abs(delta));
      error2 += delta * delta;
      reference2 += expected[i] * expected[i];
    }
    ASSERT_GT(reference2, 0.0);
    RecordProperty(name + "_max_abs", max_error);
    RecordProperty(name + "_relative_l2", std::sqrt(error2 / reference2));
    EXPECT_LE(max_error, BoutRealTolerance);
    for (auto i : actual.getRegion("RGN_GUARDS")) {
      EXPECT_EQ(actual[i], sentinel) << i.ind;
    }
  }
};
} // namespace

TEST_F(StencilIntegrationTest, ExplicitStencilsMatchEagerOperators) {
  Field3D f, g;
  f.allocate();
  g.allocate();
  for (auto i : f.getRegion("RGN_ALL")) {
    f[i] = (i.x() + i.z() * i.z()) / 64.0;
    g[i] = (i.x() * i.x() - i.y() * i.z()) / 32.0;
  }
  const auto c2 = DDZ(f, CELL_CENTRE, "C2");
  const auto c4 = DDZ(f, CELL_CENTRE, "C4");
  ASSERT_FALSE(IsFieldEqual(c2, c4, "RGN_NOBNDRY"));
  checkStencil("C2", DDZ_stencil(f, CELL_CENTRE, DIFF_C2), c2);
  checkStencil("C4", DDZ_stencil(f, CELL_CENTRE, "C4"), c4);
  checkStencil("Arakawa", bracket_arakawa(f, g), bracket(f, g, BRACKET_ARAKAWA));
}

TEST_F(StencilIntegrationTest, DirectDerivativesPreserveGuards) {
  const auto f = makeTestField(mesh_staggered, CELL_CENTRE);
  const auto parallel = makeParallelTestField(mesh_staggered, CELL_CENTRE);
  checkStencil("DDX", DDX(f, CELL_CENTRE, "diff_c2"), expectedDDX(f, CELL_CENTRE, "C2"));
  checkStencil("DDY", DDY_stencil(parallel, CELL_CENTRE, DIFF_C2),
               DDY(parallel, CELL_CENTRE, "C2"));
  checkStencil("StaggeredDDZ", DDZ_stencil(f, CELL_ZLOW, DIFF_C4),
               DDZ(f, CELL_ZLOW, "C4"));
}

#if BOUT_HAS_FFTW
TEST_F(StencilIntegrationTest, FftRemainsAnEagerMethod) {
  Field3D wave;
  wave.allocate();
  const BoutReal k = TWOPI / wave.getNz();
  for (auto i : wave.getRegion("RGN_ALL")) {
    wave[i] = std::sin(k * i.z());
  }
  EXPECT_THROW((void)DDZ_stencil(wave, CELL_CENTRE, "FFT"), BoutException);
  const auto eager = DDZ(wave, CELL_CENTRE, "FFT");
  const auto fft = DDZ_FFT(wave);
  for (auto i : wave.getRegion("RGN_NOBNDRY")) {
    const auto expected = k * std::cos(k * i.z());
    EXPECT_NEAR(eager[i], expected, FFTTolerance);
    EXPECT_NEAR(fft[i], expected, FFTTolerance);
  }
}
#endif
